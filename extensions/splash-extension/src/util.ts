/**
 * Pure helpers for the Splash extension. Kept dependency-free so they can be
 * unit tested without Tauri, Jan core, or a running Splash server.
 */

export const DEFAULT_SPLASH_BASE_URL = 'http://127.0.0.1:8000/v1'

/**
 * Normalise a user-configured Splash base URL.
 * Accepts `http://127.0.0.1:8000`, `.../v1`, and trailing slashes, and
 * always returns the OpenAI-compatible base ending in `/v1`.
 */
export function normalizeBaseUrl(raw?: string | null): string {
  const trimmed = (raw ?? '').trim()
  if (!trimmed) return DEFAULT_SPLASH_BASE_URL
  const withoutTrailingSlash = trimmed.replace(/\/+$/, '')
  if (withoutTrailingSlash.endsWith('/v1')) return withoutTrailingSlash
  return `${withoutTrailingSlash}/v1`
}

export function portFromBaseUrl(baseUrl: string): number {
  try {
    const url = new URL(normalizeBaseUrl(baseUrl))
    if (url.port) return Number(url.port)
    return url.protocol === 'https:' ? 443 : 80
  } catch {
    return 8000
  }
}

export interface SplashModel {
  id: string
  name: string
}

/** Parse an OpenAI-compatible `GET /v1/models` response body. */
export function parseModelsResponse(body: unknown): SplashModel[] {
  if (!body || typeof body !== 'object') return []
  const data = (body as { data?: unknown }).data
  if (!Array.isArray(data)) return []
  const models: SplashModel[] = []
  for (const entry of data) {
    if (!entry || typeof entry !== 'object') continue
    const id = (entry as { id?: unknown }).id
    if (typeof id !== 'string' || !id) continue
    const name = (entry as { name?: unknown }).name
    models.push({ id, name: typeof name === 'string' && name ? name : id })
  }
  return models
}

/**
 * Parse one SSE line from a streaming chat completion.
 * Returns the parsed chunk, `null` for keep-alive / [DONE] lines.
 */
export function parseSseLine(line: string): unknown | null {
  const trimmed = line.trim()
  if (!trimmed || trimmed === 'data: [DONE]' || trimmed === '[DONE]') {
    return null
  }
  if (trimmed.startsWith('data:')) {
    return JSON.parse(trimmed.slice('data:'.length).trim())
  }
  return null
}

export function splashUnavailableMessage(baseUrl: string): string {
  return (
    `Splash is not reachable at ${normalizeBaseUrl(baseUrl)}. ` +
    'Start it first, for example: splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M ' +
    '(Apple Silicon M3 or newer, macOS 26.4 or later), then reload the model in Jan.'
  )
}

/** Same model-id grammar as the MLX extension. */
export function isValidModelId(id: string): boolean {
  if (!/^[a-zA-Z0-9/_\-\.]+$/.test(id)) return false
  return id.split('/').every((s) => s !== '' && s !== '.' && s !== '..')
}

/**
 * Merge Jan-managed models with models the Splash server reports.
 * Managed entries win on id collision (they carry size/capabilities from
 * model.yml); server-only models still appear so a user-run Splash works
 * without downloading anything through Jan.
 */
export function mergeModels<T extends { id: string }>(
  managed: T[],
  server: T[]
): T[] {
  const seen = new Set(managed.map((m) => m.id))
  return [...managed, ...server.filter((m) => !seen.has(m.id))]
}

/** Exact command to serve a Jan-downloaded GGUF with Splash. */
export function splashServeCommand(modelId: string, modelPath: string): string {
  const dir = modelPath.endsWith('.gguf')
    ? modelPath.substring(0, modelPath.lastIndexOf('/'))
    : modelPath
  return `splash serve --model local/${modelId} --model-dir ${dir}`
}
