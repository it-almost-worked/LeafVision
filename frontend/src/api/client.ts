import type { AnalysisMode, Health, Models, ModelMode, Result, Results } from '../types/api'

const base = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

async function request(path: string, signal: AbortSignal, body?: FormData) {
  const response = await fetch(base + path, {
    method: body ? 'POST' : 'GET', body,
    signal: AbortSignal.any([signal, AbortSignal.timeout(body ? 60000 : 8000)])
  })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Request failed (' + response.status + ')')
  }
  return response
}

export async function health(signal: AbortSignal): Promise<Health> {
  return (await request('/health', signal)).json()
}

export async function models(signal: AbortSignal): Promise<Models> {
  return (await request('/models', signal)).json()
}

export async function analyze(file: File, mode: AnalysisMode, signal: AbortSignal): Promise<Results> {
  const body = new FormData()
  body.set('file', file)
  body.set('top_k', '3')
  if (mode === 'compare') return (await request('/compare', signal, body)).json()
  body.set('mode', mode)
  const result: Result = await (await request('/predict', signal, body)).json()
  return { [mode]: result }
}

export async function gradCam(file: File, mode: ModelMode, index: number, signal: AbortSignal) {
  const body = new FormData()
  body.set('file', file)
  body.set('mode', mode)
  body.set('class_idx', String(index))
  return (await request('/gradcam', signal, body)).blob()
}
