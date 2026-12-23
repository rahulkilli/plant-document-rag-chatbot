import { useCallback, useEffect, useRef, useState } from 'react'
import { getProgress, getStatus, loadSample, sendChat, uploadPdf } from './api'
import ChatWindow from './components/ChatWindow'
import Sidebar from './components/Sidebar'
import type { ChatMessage, ChatSession, StatusResponse, UploadState } from './types'

// Only 'checking' (the brief initial /status call) blocks the screen. There
// used to be a third phase, 'upload', that showed a full-page drop zone
// instead of the chat until a PDF finished processing — replaced with an
// attach button inside the chat bar itself (see ChatWindow) so the app opens
// straight into chat every time, whether or not a document is loaded yet.
type Phase = 'checking' | 'chat'

const SESSIONS_KEY = 'plant-doc-chat-sessions'
const ACTIVE_KEY = 'plant-doc-active-session'
const UPLOAD_POLL_MS = 1200
const WARMUP_POLL_MS = 3000

function makeSessionId(): string {
  return typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function newSession(): ChatSession {
  return { id: makeSessionId(), title: 'New chat', messages: [], createdAt: Date.now() }
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY)
    const parsed = raw ? JSON.parse(raw) : null
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function App() {
  const [phase, setPhase] = useState<Phase>('checking')
  const [faq, setFaq] = useState<string[]>([])
  const [docReady, setDocReady] = useState(false)
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string>('')
  const [sending, setSending] = useState(false)
  const [jumpTarget, setJumpTarget] = useState<{ sessionId: string; msgIndex: number; nonce: number } | null>(null)
  const [uploadState, setUploadState] = useState<UploadState>({ busy: false, percent: 0, desc: '', error: null })
  const uploadPollRef = useRef<number | null>(null)
  const [docInfo, setDocInfo] = useState<{ name: string; isSample: boolean; sampleAvailable: boolean }>({
    name: '',
    isSample: false,
    sampleAvailable: false,
  })
  const [warmingUp, setWarmingUp] = useState(false)

  const applyStatus = useCallback((s: StatusResponse) => {
    setDocReady(s.ready)
    setFaq(s.ready ? s.faq : [])
    setDocInfo({ name: s.ready ? s.filename ?? '' : '', isSample: !!s.is_sample, sampleAvailable: !!s.sample_available })
    setWarmingUp(!s.ready && !!s.loading)
  }, [])

  // On a cold start the server indexes the sample document in the
  // background; keep checking until it's ready so the page updates by itself.
  useEffect(() => {
    if (!warmingUp) return
    const t = window.setInterval(() => {
      getStatus().then(applyStatus).catch(() => {})
    }, WARMUP_POLL_MS)
    return () => window.clearInterval(t)
  }, [warmingUp, applyStatus])

  useEffect(() => {
    getStatus()
      .then((s) => {
        applyStatus(s)
        const restored = loadSessions()
        if (restored.length > 0) {
          const savedActive = localStorage.getItem(ACTIVE_KEY)
          const activeExists = savedActive && restored.some((r) => r.id === savedActive)
          setSessions(restored)
          setActiveSessionId(activeExists ? (savedActive as string) : restored[0].id)
        } else {
          const s0 = newSession()
          setSessions([s0])
          setActiveSessionId(s0.id)
        }
        setPhase('chat')
      })
      .catch(() => {
        // Backend not reachable yet (e.g. a hosting platform still waking
        // it up): keep polling until it answers.
        setWarmingUp(true)
        // Status check failed (backend still starting up, etc.) — still open
        // the chat UI; docReady stays false so it shows the "attach a PDF"
        // prompt, and the attach button lets the user retry once it's up.
        const s0 = newSession()
        setSessions([s0])
        setActiveSessionId(s0.id)
        setPhase('chat')
      })
  }, [applyStatus])

  useEffect(() => {
    return () => {
      if (uploadPollRef.current) window.clearInterval(uploadPollRef.current)
    }
  }, [])

  useEffect(() => {
    // Until the saved sessions have been restored (phase leaves 'checking'),
    // `sessions` is just the initial empty array; saving it here would wipe
    // the stored chats before they're ever read back.
    if (phase !== 'chat') return
    try {
      if (sessions.length === 0) {
        localStorage.removeItem(SESSIONS_KEY)
      } else {
        localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions))
      }
    } catch {
      // storage full or unavailable — sessions just won't survive a refresh
    }
  }, [sessions, phase])

  useEffect(() => {
    if (!activeSessionId) return
    try {
      localStorage.setItem(ACTIVE_KEY, activeSessionId)
    } catch {
      // ignore
    }
  }, [activeSessionId])

  const handleNewChat = () => {
    const s0 = newSession()
    setSessions((prev) => [s0, ...prev])
    setActiveSessionId(s0.id)
    setJumpTarget(null)
  }

  const handleSelectSession = (id: string) => {
    setActiveSessionId(id)
    setJumpTarget(null)
  }

  const handleDeleteSession = (id: string) => {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id)
      if (id === activeSessionId) {
        if (next.length > 0) {
          setActiveSessionId(next[0].id)
        } else {
          // Never leave the app with zero sessions — the localStorage effect
          // above treats an empty array as "nothing saved yet" and clears
          // the key, so deleting the last chat needs a fresh one in its
          // place, same as a first-ever visit gets.
          const s0 = newSession()
          setActiveSessionId(s0.id)
          return [s0]
        }
      }
      return next
    })
    setJumpTarget(null)
  }

  const handleClearHistory = () => {
    const s0 = newSession()
    setSessions([s0])
    setActiveSessionId(s0.id)
    setJumpTarget(null)
  }

  const handleJumpToQuestion = (sessionId: string, msgIndex: number) => {
    setActiveSessionId(sessionId)
    setJumpTarget({ sessionId, msgIndex, nonce: Date.now() })
  }

  const pollUploadProgress = useCallback(() => {
    uploadPollRef.current = window.setInterval(async () => {
      try {
        const p = await getProgress()
        setUploadState((prev) => ({ ...prev, percent: p.percent, desc: p.desc }))
        if (p.state === 'done' && p.result) {
          if (uploadPollRef.current) window.clearInterval(uploadPollRef.current)
          setUploadState({ busy: false, percent: 0, desc: '', error: null })
          setFaq(p.result.faq)
          setDocReady(true)
          getStatus().then(applyStatus).catch(() => {})
          // A freshly (re)processed document starts its own new chat, rather
          // than appending to whatever was on screen for the previous one.
          const s0 = newSession()
          setSessions((prev) => [s0, ...prev])
          setActiveSessionId(s0.id)
        } else if (p.state === 'error') {
          if (uploadPollRef.current) window.clearInterval(uploadPollRef.current)
          setUploadState({ busy: false, percent: 0, desc: '', error: p.error || 'Processing failed.' })
        }
      } catch (e) {
        if (uploadPollRef.current) window.clearInterval(uploadPollRef.current)
        setUploadState({ busy: false, percent: 0, desc: '', error: e instanceof Error ? e.message : String(e) })
      }
    }, UPLOAD_POLL_MS)
  }, [applyStatus])

  const handleUploadPdf = useCallback(
    async (file: File) => {
      if (!file.name.toLowerCase().endsWith('.pdf')) {
        setUploadState({ busy: false, percent: 0, desc: '', error: 'Only PDF files are accepted.' })
        return
      }
      setUploadState({ busy: true, percent: 0, desc: 'Uploading...', error: null })
      try {
        await uploadPdf(file)
        pollUploadProgress()
      } catch (e) {
        setUploadState({ busy: false, percent: 0, desc: '', error: e instanceof Error ? e.message : String(e) })
      }
    },
    [pollUploadProgress],
  )

  const handleLoadSample = async () => {
    try {
      applyStatus(await loadSample())
      handleNewChat()
    } catch (e) {
      setUploadState({ busy: false, percent: 0, desc: '', error: e instanceof Error ? e.message : String(e) })
    }
  }

  const activeMessages = sessions.find((s) => s.id === activeSessionId)?.messages ?? []

  const handleSend = async (query: string) => {
    const priorMessages = activeMessages
    const optimistic: ChatMessage = { role: 'user', content: query }
    setSessions((prev) =>
      prev.map((s) => (s.id === activeSessionId ? { ...s, messages: [...s.messages, optimistic] } : s)),
    )
    setSending(true)
    try {
      const res = await sendChat(query, priorMessages)
      setSessions((prev) =>
        prev.map((s) =>
          s.id === activeSessionId
            ? { ...s, messages: res.history, title: s.title === 'New chat' ? query.slice(0, 48) : s.title }
            : s,
        ),
      )
    } catch (e) {
      const errMsg: ChatMessage = {
        role: 'assistant',
        content: `❌ **Error:** ${e instanceof Error ? e.message : String(e)}`,
      }
      setSessions((prev) =>
        prev.map((s) => (s.id === activeSessionId ? { ...s, messages: [...s.messages, errMsg] } : s)),
      )
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-white">
      <div className="flex min-h-0 flex-1">
        {phase === 'chat' && (
          <Sidebar
            faq={faq}
            sessions={sessions}
            activeSessionId={activeSessionId}
            onNewChat={handleNewChat}
            onSelectSession={handleSelectSession}
            onDeleteSession={handleDeleteSession}
            onClearHistory={handleClearHistory}
            onPickSuggestion={handleSend}
            onJumpToQuestion={handleJumpToQuestion}
            disabled={sending || uploadState.busy}
            docName={docInfo.name}
            isSample={docInfo.isSample}
            canLoadSample={docInfo.sampleAvailable}
            onLoadSample={handleLoadSample}
          />
        )}
        <main className="min-h-0 flex-1 bg-white">
          {phase === 'checking' && (
            <div className="flex h-full items-center justify-center gap-2 text-sm text-slate-500">
              <span className="h-2 w-2 animate-ping rounded-full bg-brand-400" />
              Loading…
            </div>
          )}
          {phase === 'chat' && (
            <ChatWindow
              messages={activeMessages}
              sending={sending}
              docReady={docReady}
              uploadState={uploadState}
              onSend={handleSend}
              onUploadPdf={handleUploadPdf}
              scrollTarget={jumpTarget && jumpTarget.sessionId === activeSessionId ? jumpTarget : null}
              docName={docInfo.name}
              faq={faq}
              warmingUp={warmingUp}
            />
          )}
        </main>
      </div>
    </div>
  )
}

export default App
