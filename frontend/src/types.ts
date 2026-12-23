export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
}

export interface ChatSession {
  id: string
  title: string
  messages: ChatMessage[]
  createdAt: number
}

export interface StatusResponse {
  status: string
  badge: string
  n_chunks: number
  n_images: number
  faq: string[]
  ready: boolean
  loading?: boolean
  filename?: string
  is_sample?: boolean
  sample_available?: boolean
  demo_mode?: boolean
  max_upload_mb?: number
}

export interface ProcessResult {
  status: string
  badge: string
  n_chunks: number
  n_images: number
  faq: string[]
  message: string
}

export interface ProcessProgress {
  state: 'idle' | 'running' | 'done' | 'error'
  percent: number
  desc: string
  job_id: string
  filename: string
  started_at: number
  result: ProcessResult | null
  error: string | null
}

export interface ChatResponse {
  history: ChatMessage[]
  n_visuals: number
}

export interface UploadState {
  busy: boolean
  percent: number
  desc: string
  error: string | null
}
