import type { ChatSession } from '../types'

// A short, human date for a session's createdAt timestamp — "Today"/
// "Yesterday" for the last two days (the common case while actively
// working), a plain date otherwise. No year shown for the current year,
// since that's just noise for a chat history that mostly holds recent days.
function formatSessionDate(ts: number): string {
  const d = new Date(ts)
  const now = new Date()
  const startOfDay = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime()
  const daysAgo = Math.round((startOfDay(now) - startOfDay(d)) / 86400000)
  if (daysAgo === 0) return `Today, ${d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`
  if (daysAgo === 1) return `Yesterday, ${d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`
  const opts: Intl.DateTimeFormatOptions =
    d.getFullYear() === now.getFullYear() ? { month: 'short', day: 'numeric' } : { month: 'short', day: 'numeric', year: 'numeric' }
  return d.toLocaleDateString([], opts)
}

export default function Sidebar({
  faq,
  sessions,
  activeSessionId,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onClearHistory,
  onPickSuggestion,
  onJumpToQuestion,
  disabled,
  docName,
  isSample,
  canLoadSample,
  onLoadSample,
}: {
  faq: string[]
  sessions: ChatSession[]
  activeSessionId: string
  onNewChat: () => void
  onSelectSession: (id: string) => void
  onDeleteSession: (id: string) => void
  onClearHistory: () => void
  onPickSuggestion: (question: string) => void
  onJumpToQuestion: (sessionId: string, msgIndex: number) => void
  disabled: boolean
  docName?: string
  isSample?: boolean
  canLoadSample?: boolean
  onLoadSample?: () => void
}) {
  const questions = faq.filter((q) => q.trim().length > 0)

  // Every question ever asked, across every chat — newest chat first (matching
  // `sessions`' own order), oldest-to-newest within each chat.
  const allQuestions = sessions.flatMap((s) =>
    s.messages
      .map((m, i) => ({ msgIndex: i, text: m.content, role: m.role }))
      .filter((m) => m.role === 'user')
      .map((m) => ({ sessionId: s.id, msgIndex: m.msgIndex, text: m.text })),
  )

  return (
    <aside className="hidden w-72 shrink-0 flex-col border-r border-slate-200 bg-slate-50 md:flex">
      <div className="border-b border-slate-200 px-3.5 py-3.5">
        <div className="flex items-center gap-2.5">
          <img src="/favicon.svg" alt="" className="h-9 w-9" />
          <div>
            <p className="font-display text-[15px] font-bold leading-tight text-slate-800">Plant Document Assistant</p>
            <p className="text-[11px] font-semibold tracking-wide text-slate-500">RAG CHATBOT</p>
          </div>
        </div>
        {docName && (
          <div className="mt-3 rounded-lg border border-slate-200 bg-white px-2.5 py-2">
            <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">Current document</p>
            <p className="truncate text-xs font-medium text-slate-700" title={docName}>
              {docName}
            </p>
            {canLoadSample && !isSample && (
              <button
                type="button"
                onClick={onLoadSample}
                disabled={disabled}
                className="mt-1 text-[11px] font-medium text-brand-600 hover:underline disabled:opacity-50"
              >
                Switch back to the sample manual
              </button>
            )}
          </div>
        )}
      </div>
      <div className="p-3">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm font-medium text-slate-800 shadow-sm transition hover:border-brand-400/60 hover:bg-brand-50 active:scale-[0.98]"
        >
          <svg className="h-4 w-4 text-brand-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4.5v15m7.5-7.5h-15" />
          </svg>
          New Chat
        </button>
      </div>

      <div className="thin-scroll min-h-0 flex-1 overflow-y-auto px-3 pb-3">
        {questions.length > 0 && (
          <div className="mb-4">
            <p className="mb-1.5 px-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Suggested
            </p>
            <div className="flex flex-col gap-1.5">
              {questions.map((q, i) => (
                <button
                  key={i}
                  type="button"
                  disabled={disabled}
                  onClick={() => onPickSuggestion(q)}
                  className="flex items-start gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-slate-600 transition hover:bg-slate-200/70 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <svg
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-brand-500"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M9.879 7.519c1.171-1.025 3.071-1.025 4.242 0 1.172 1.025 1.172 2.687 0 3.712-.203.179-.43.326-.67.442-.745.361-1.45.999-1.45 1.827v.75M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z"
                    />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 17.25h.007v.008H12v-.008Z" />
                  </svg>
                  <span className="leading-snug">{q}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {sessions.length > 0 && (
          <div>
            <div className="mb-1.5 flex items-center justify-between px-1">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">Recent</p>
              <button
                type="button"
                title="Delete every saved chat"
                onClick={() => {
                  if (window.confirm('Clear all chat history? This deletes every saved chat and starts a fresh one — this can\'t be undone.')) {
                    onClearHistory()
                  }
                }}
                className="text-[11px] font-medium text-slate-400 transition hover:text-red-600"
              >
                Clear all
              </button>
            </div>
            <div className="flex flex-col gap-1">
              {sessions.map((s) => (
                <div
                  key={s.id}
                  className={`group flex items-center gap-1 rounded-lg pl-2.5 pr-1 py-2 transition ${
                    s.id === activeSessionId ? 'bg-brand-100' : 'hover:bg-slate-200/70'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectSession(s.id)}
                    className={`min-w-0 flex-1 truncate text-left text-xs ${
                      s.id === activeSessionId ? 'text-slate-900' : 'text-slate-600 group-hover:text-slate-900'
                    }`}
                  >
                    <span className="block truncate">{s.title}</span>
                    <span className="mt-0.5 block truncate text-[10px] text-slate-400">
                      {formatSessionDate(s.createdAt)}
                    </span>
                  </button>
                  <button
                    type="button"
                    title="Delete chat"
                    onClick={(e) => {
                      e.stopPropagation()
                      if (window.confirm(`Delete "${s.title}"? This can't be undone.`)) {
                        onDeleteSession(s.id)
                      }
                    }}
                    className="shrink-0 rounded-md p-1.5 text-slate-400 opacity-0 transition hover:bg-slate-200 hover:text-red-600 focus-visible:opacity-100 group-hover:opacity-100"
                  >
                    <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="m14.74 9-.346 9m-4.788 0L9.26 9m9.968-3.21c.342.052.682.107 1.022.166m-1.022-.165L18.16 19.673a2.25 2.25 0 0 1-2.244 2.077H8.084a2.25 2.25 0 0 1-2.244-2.077L4.772 5.79m14.456 0a48.108 48.108 0 0 0-3.478-.397m-12 .562c.34-.059.68-.114 1.022-.165m0 0a48.11 48.11 0 0 1 3.478-.397m7.5 0v-.916c0-1.18-.91-2.164-2.09-2.201a51.964 51.964 0 0 0-3.32 0c-1.18.037-2.09 1.022-2.09 2.201v.916m7.5 0a48.667 48.667 0 0 0-7.5 0"
                      />
                    </svg>
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {allQuestions.length > 0 && (
          <div>
            <p className="mb-1.5 px-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              History
            </p>
            <div className="flex flex-col gap-1">
              {allQuestions.map((q, i) => (
                <button
                  key={`${q.sessionId}-${q.msgIndex}-${i}`}
                  type="button"
                  onClick={() => onJumpToQuestion(q.sessionId, q.msgIndex)}
                  className="truncate rounded-lg px-2.5 py-2 text-left text-xs text-slate-500 transition hover:bg-slate-200/70 hover:text-slate-800"
                  title={q.text}
                >
                  {q.text}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  )
}
