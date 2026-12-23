import { useEffect, useRef, useState } from 'react'
import type { ChatMessage, UploadState } from '../types'
import MessageBubble from './MessageBubble'

// The text input's own state lives here, isolated from ChatWindow — so a
// keystroke only re-renders this small component, not the entire message
// list (which previously re-ran a full Markdown/HTML render pass on every
// past message, on every keystroke, since `input` used to live in the same
// component that renders `messages`).
function MessageInput({
  sending,
  docReady,
  uploadState,
  onSend,
  onUploadPdf,
}: {
  sending: boolean
  docReady: boolean
  uploadState: UploadState
  onSend: (query: string) => void
  onUploadPdf: (file: File) => void
}) {
  const [input, setInput] = useState('')
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  // rows={1} alone doesn't grow with content — a second line just got
  // clipped inside the fixed-height box. Resize the element to fit its
  // content on every change, capped by the max-h-32 class below (which then
  // takes over via its own scrollbar for anything taller).
  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [input])

  const canSend = docReady && !sending && !uploadState.busy && input.trim().length > 0

  const submit = () => {
    if (!canSend) return
    onSend(input.trim())
    setInput('')
  }

  // No outer "docked bar" chrome here (border-t, background, positioning) —
  // this component is reused in two different layouts (see ChatWindow
  // below): centered on the empty-state screen before any messages exist,
  // and docked to the bottom once a conversation is underway. The caller
  // wraps it in whichever container fits.
  return (
    <div>
      {uploadState.busy && (
        <div className="mb-2 animate-fade-up rounded-xl border border-brand-200 bg-brand-50 px-3 py-2">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="font-medium text-brand-800">{uploadState.desc || 'Processing…'}</span>
            <span className="font-semibold text-brand-600">{Math.round(uploadState.percent * 100)}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-brand-100">
            <div
              className="h-full rounded-full bg-gradient-to-r from-brand-400 to-brand-600 transition-all duration-300"
              style={{ width: `${Math.round(uploadState.percent * 100)}%` }}
            />
          </div>
        </div>
      )}
      {uploadState.error && (
        <p className="mb-2 animate-fade-up rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {uploadState.error}
        </p>
      )}
      <div className="flex items-end gap-2 rounded-2xl border border-slate-200 bg-white p-1.5 shadow-sm transition focus-within:border-brand-400 focus-within:ring-2 focus-within:ring-brand-100">
        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0]
            if (file) onUploadPdf(file)
            e.target.value = ''
          }}
        />
        <button
          type="button"
          title={docReady ? 'Attach a different PDF' : 'Attach a PDF to get started'}
          onClick={() => fileInputRef.current?.click()}
          disabled={uploadState.busy}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-slate-500 transition hover:bg-slate-100 hover:text-brand-600 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <svg className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4.5v15m7.5-7.5h-15" />
          </svg>
        </button>
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          rows={1}
          disabled={!docReady}
          placeholder={docReady ? 'Ask about the document…' : 'Attach a PDF above to start asking questions…'}
          className="max-h-32 flex-1 resize-none overflow-y-auto rounded-xl bg-transparent px-2.5 py-2 text-sm text-slate-800 outline-none placeholder:text-slate-400 disabled:cursor-not-allowed"
        />
        <button
          type="button"
          onClick={submit}
          disabled={!canSend}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-brand-500 to-brand-700 text-white shadow-sm transition hover:brightness-105 active:scale-95 disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:brightness-100"
        >
          <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M6 12 3.269 3.126A59.769 59.769 0 0 1 21.485 12 59.768 59.768 0 0 1 3.27 20.876L5.999 12Zm0 0h7.5"
            />
          </svg>
        </button>
      </div>
    </div>
  )
}

export default function ChatWindow({
  messages,
  sending,
  docReady,
  uploadState,
  onSend,
  onUploadPdf,
  scrollTarget,
  docName,
  faq = [],
  warmingUp = false,
}: {
  messages: ChatMessage[]
  sending: boolean
  docReady: boolean
  uploadState: UploadState
  onSend: (query: string) => void
  onUploadPdf: (file: File) => void
  scrollTarget?: { msgIndex: number; nonce: number } | null
  docName?: string
  faq?: string[]
  warmingUp?: boolean
}) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, sending])

  // Jumping in from the sidebar's "History" list — scroll to that specific
  // question instead of the bottom, and briefly highlight it so it's easy to
  // spot in a long transcript. Runs after the bottom-scroll effect above, so
  // it wins when both fire on the same session switch.
  useEffect(() => {
    if (!scrollTarget) return
    const el = document.getElementById(`msg-${scrollTarget.msgIndex}`)
    if (!el) return
    el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    el.classList.add('ring-2', 'ring-brand-400', 'ring-offset-2')
    const t = setTimeout(() => {
      el.classList.remove('ring-2', 'ring-brand-400', 'ring-offset-2')
    }, 1600)
    return () => clearTimeout(t)
  }, [scrollTarget])

  const suggestions = faq.filter((q) => q.trim().length > 0).slice(0, 4)

  const emptyStateBlock = (
    <div className="flex flex-col items-center text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-slate-200 bg-slate-100">
        <svg className="h-6 w-6 text-brand-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          {docReady ? (
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={1.6}
              d="M8.625 12a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H8.25m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H12m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0h-.375M21 12c0 4.556-4.03 8.25-9 8.25a9.764 9.764 0 0 1-2.555-.337A5.972 5.972 0 0 1 5.41 20.97a5.969 5.969 0 0 1-.474-.065 4.48 4.48 0 0 0 .978-2.025c.09-.457-.133-.901-.467-1.226C3.93 16.178 3 14.189 3 12c0-4.556 4.03-8.25 9-8.25s9 3.694 9 8.25Z"
            />
          ) : (
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={1.6}
              d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"
            />
          )}
        </svg>
      </div>
      {docReady ? (
        <>
          <p className="text-sm font-medium text-slate-700">Ask a question about the document</p>
          {docName && (
            <p className="mt-0.5 text-xs text-slate-400">
              Loaded: <span className="font-medium text-slate-600">{docName}</span>
            </p>
          )}
          {suggestions.length > 0 && (
            <div className="mt-4 flex max-w-2xl flex-wrap justify-center gap-2">
              {suggestions.map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={sending}
                  onClick={() => onSend(q)}
                  className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-left text-xs text-slate-600 shadow-sm transition hover:border-brand-300 hover:bg-brand-50 hover:text-slate-900 disabled:opacity-50"
                >
                  {q}
                </button>
              ))}
            </div>
          )}
        </>
      ) : warmingUp ? (
        <>
          <p className="flex items-center gap-2 text-sm font-medium text-slate-700">
            <span className="h-2 w-2 animate-ping rounded-full bg-brand-400" />
            Loading the sample document…
          </p>
          <p className="mt-0.5 text-xs text-slate-400">
            The demo server was asleep; this takes about a minute on the first visit.
          </p>
        </>
      ) : (
        <>
          <p className="text-sm font-medium text-slate-700">No document loaded yet</p>
          <p className="mt-0.5 text-xs text-slate-400">
            Use the <span className="font-semibold text-brand-600">+</span> button below to attach a PDF
          </p>
        </>
      )}
    </div>
  )

  const inputProps = { sending, docReady, uploadState, onSend, onUploadPdf }

  // Before any message exists, the input sits centered in the middle of the
  // screen (matching the ChatGPT/DeepSeek "Where should we begin?" landing
  // pattern) rather than docked to the bottom — there's no transcript above
  // it yet to scroll, so pinning it to the bottom just leaves a mostly-empty
  // page with the input awkwardly far from the empty-state message. Once the
  // first message lands, it switches to the normal bottom-docked bar above
  // the growing transcript.
  if (messages.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-4">
        <div className="w-full max-w-3xl">
          <div className="mb-6">{emptyStateBlock}</div>
          <MessageInput {...inputProps} />
        </div>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col">
      <div className="thin-scroll flex-1 overflow-y-auto px-4 py-5">
        <div className="mx-auto flex max-w-3xl flex-col gap-4">
          {messages.map((m, i) => (
            <MessageBubble key={i} message={m} id={`msg-${i}`} />
          ))}
          {sending && (
            <div className="flex animate-fade-up items-end gap-2.5">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-slate-200 bg-white shadow-sm">
                <img src="/favicon.svg" alt="" className="h-5 w-5 object-contain" />
              </div>
              <div className="rounded-2xl rounded-bl-md border border-slate-200 bg-white px-4 py-3 shadow-sm">
                <span className="flex gap-1">
                  <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand-400 [animation-delay:-0.3s]" />
                  <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand-400 [animation-delay:-0.15s]" />
                  <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand-400" />
                </span>
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      <div className="border-t border-slate-200 bg-white/90 px-4 py-3 backdrop-blur-sm">
        <div className="mx-auto max-w-3xl">
          <MessageInput {...inputProps} />
        </div>
      </div>
    </div>
  )
}
