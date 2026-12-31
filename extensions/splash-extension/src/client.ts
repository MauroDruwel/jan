/**
 * Pure protocol, validation, and request/stream helpers for Splash.
 *
 * Kept free of Tauri and `@janhq/core` imports so every rule can be tested
 * directly in Node without mocking host globals.
 */

export const DEFAULT_SPLASH_BASE_URL = 'http://127.0.0.1:8000/v1'
export const DEFAULT_SPLASH_CTX_LEN = 32768
export const DEFAULT_SPLASH_TIMEOUT_S = 600
export const SPLASH_MODELS_PREFIX = 'splash/models/'

export type SplashModelFormat = 'gguf' | 'mlx' | 'unknown'

export interface SplashRemoteModel {
  id: string
  name: string
  ownedBy?: string
  contextLength?: number
  capabilities: string[]
}

export interface SplashHealthStatus {
  healthy: boolean
  code: 'ok' | 'engine_exit_overdue' | 'engine_recovering' | 'error'
  detail?: string
}

export interface SplashServeCommandOpts {
  mmprojPath?: string
  specDraftPath?: string
  port?: number
  hasApiKey?: boolean
}

export type ParsedSseLine =
  | { kind: 'chunk'; data: unknown }
  | { kind: 'error'; message: string }
  | { kind: 'done' }
  | { kind: 'ignore' }

const UNSUPPORTED_REQUEST_KEYS: ReadonlySet<string> = new Set([
  'repeat_penalty',
  'repeat_last_n',
  'json_schema',
  'mirostat',
  'mirostat_tau',
  'mirostat_eta',
  'dry_multiplier',
  'dry_base',
  'dry_allowed_length',
  'dry_penalty_last_n',
  'dry_sequence_breakers',
  'xtc_probability',
  'xtc_threshold',
  'dynatemp_range',
  'dynatemp_exp',
  'dynatemp_exponent',
  'typical_p',
  'top_n_sigma',
  'grammar',
  'samplers',
  'backend_sampling',
  'thinking_budget_tokens',
  'ignore_eos',
])

/**
 * Normalize a user-supplied Splash endpoint to its OpenAI-compatible `/v1` base.
 * Accepts bare origins (`http://127.0.0.1:8000`), `/v1` URLs, and trailing slashes.
 */
export function normalizeBaseUrl(raw?: string | null): string {
  const trimmed = (raw ?? '').trim()
  if (!trimmed) return DEFAULT_SPLASH_BASE_URL
  const clean = trimmed.replace(/\/+$/, '')
  return clean.endsWith('/v1') ? clean : `${clean}/v1`
}

/** Return the server origin (used for `GET /health`), stripped of `/v1`. */
export function originFromBaseUrl(baseUrl: string): string {
  const normalized = normalizeBaseUrl(baseUrl)
  try {
    const parsed = new URL(normalized)
    return parsed.origin
  } catch {
    return normalized.replace(/\/v1$/, '')
  }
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

/** Only attach an Authorization header when an API key is actually configured. */
export function buildAuthHeaders(apiKey?: string | null): Record<string, string> {
  const key = (apiKey ?? '').trim()
  return key ? { Authorization: `Bearer ${key}` } : {}
}

/** Safe model ID grammar matching Jan's local providers (no traversal). */
export function isValidModelId(id: string): boolean {
  if (!id || !/^[a-zA-Z0-9/_\-\.]+$/.test(id)) return false
  return id.split('/').every((seg) => seg !== '' && seg !== '.' && seg !== '..')
}

export function isAbsoluteModelPath(modelPath: string): boolean {
  return modelPath.startsWith('/') || /^[a-zA-Z]:[\\/]/.test(modelPath)
}

/** True only for syntactically valid `https://` URLs. */
export function isHttpsUrl(raw: string): boolean {
  try {
    return new URL(raw).protocol === 'https:'
  } catch {
    return false
  }
}

/** True when `raw` carries any URL scheme (`http://`, `https://`, `file://`, etc.). */
export function hasUrlScheme(raw: string): boolean {
  return /^[a-zA-Z][a-zA-Z\d+\-.]*:\/\//.test(raw)
}

/** Single path segment with no separators, traversal, drive colon, or control chars. */
export function isSafeFilename(name: string): boolean {
  if (!name || name === '.' || name === '..') return false
  if (/[/\\:\0-\x1f]/.test(name)) return false
  return true
}

/** Relative file path restricted strictly within a model directory. */
export function isSafeRelativeFilePath(relPath: string): boolean {
  if (!relPath || isAbsoluteModelPath(relPath) || relPath.includes('\\')) {
    return false
  }
  const segments = relPath.split('/')
  return segments.length > 0 && segments.every((seg) => isSafeFilename(seg))
}

/**
 * Extract a safe basename from an HTTPS URL, throwing on traversal or encoded
 * path separators. Uses `fallback` only when the URL path has no basename.
 */
export function safeFileNameFromUrl(rawUrl: string, fallback: string): string {
  const parsed = new URL(rawUrl)
  // Inspect the raw path before WHATWG URL normalization collapses dot-segments
  // like `/models/%2e%2e` into `/`.
  const withoutQuery = rawUrl.split('?')[0].split('#')[0]
  const schemeEnd = withoutQuery.indexOf('://')
  const pathStart = schemeEnd >= 0 ? withoutQuery.indexOf('/', schemeEnd + 3) : -1
  const rawPath = pathStart >= 0 ? withoutQuery.slice(pathStart) : parsed.pathname
  const rawSegment = rawPath.split('/').pop() ?? ''
  if (!rawSegment) return fallback
  let decoded = rawSegment
  try {
    decoded = decodeURIComponent(rawSegment)
  } catch {
    throw new Error(`Invalid URL-encoded filename in ${rawUrl}`)
  }
  if (!isSafeFilename(decoded)) {
    throw new Error(`Unsafe download filename "${decoded}" in ${rawUrl}`)
  }
  return decoded
}

/**
 * True only when `modelPath` is a relative path strictly inside
 * `splash/models/<modelId>/`, protecting external imports during delete/rename.
 */
export function isManagedSubpath(modelPath: string, modelId: string): boolean {
  if (!modelPath || isAbsoluteModelPath(modelPath)) return false
  const normalized = modelPath.replace(/\\/g, '/')
  if (normalized.split('/').some((seg) => seg === '..' || seg === '.')) {
    return false
  }
  return normalized.startsWith(`${SPLASH_MODELS_PREFIX}${modelId}/`)
}

export function detectModelFormat(modelPath: string): SplashModelFormat {
  const lower = modelPath.toLowerCase()
  if (lower.endsWith('.gguf')) return 'gguf'
  if (lower.endsWith('.safetensors')) return 'mlx'
  return 'unknown'
}

/** Quote a path for copy-pasteable shell commands only when needed. */
export function shellQuote(value: string): string {
  if (/^[a-zA-Z0-9_./:@=-]+$/.test(value)) return value
  return `'${value.replace(/'/g, `'\\''`)}'`
}

/**
 * Build the documented `splash serve` command for a Jan-managed or imported
 * local model (GGUF file, split GGUF dir, or MLX safetensors dir).
 */
export function formatServeCommand(
  modelId: string,
  modelPath: string,
  opts: SplashServeCommandOpts = {}
): string {
  const serveModelId = modelId.startsWith('local/')
    ? modelId
    : `local/${modelId}`
  const parts = [
    'splash serve',
    '--model',
    shellQuote(serveModelId),
    '--model-dir',
    shellQuote(modelPath),
  ]
  if (opts.specDraftPath) {
    parts.push('--draft-model', shellQuote(opts.specDraftPath))
  }
  if (opts.mmprojPath) {
    parts.push('--mmproj', shellQuote(opts.mmprojPath))
  }
  if (opts.port && opts.port !== 8000) {
    parts.push('--port', String(opts.port))
  }
  if (opts.hasApiKey) {
    parts.push('--api-key', '"$SPLASH_API_KEY"')
  }
  return parts.join(' ')
}

export function formatUnavailableError(
  baseUrl: string,
  target?: { modelId: string; modelPath?: string } & SplashServeCommandOpts
): string {
  const endpoint = normalizeBaseUrl(baseUrl)
  const hint = target?.modelPath
    ? formatServeCommand(target.modelId, target.modelPath, target)
    : 'splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M'
  return (
    `Splash server is not reachable at ${endpoint}. ` +
    `Install via \`brew install incoai/tap/splash\` (Apple Silicon M3+, macOS 26.4+) ` +
    `and start it with: ${hint}`
  )
}

export function parseHealthResponse(
  status: number,
  body: unknown
): SplashHealthStatus {
  const payload =
    body && typeof body === 'object' ? (body as Record<string, unknown>) : {}
  const state = typeof payload.status === 'string' ? payload.status : ''
  if (status >= 200 && status < 300 && (!state || state === 'ok')) {
    return { healthy: true, code: 'ok' }
  }
  if (state === 'engine_exit_overdue') {
    return {
      healthy: false,
      code: 'engine_exit_overdue',
      detail: 'Splash engine process is still exiting; wait a moment and retry.',
    }
  }
  if (state === 'engine_recovering') {
    return {
      healthy: false,
      code: 'engine_recovering',
      detail: 'Splash engine is restarting; retry shortly.',
    }
  }
  return {
    healthy: false,
    code: 'error',
    detail: state || `HTTP ${status}`,
  }
}

/** Parse OpenAI-compatible and Splash-extended `GET /v1/models` responses. */
export function parseModelsResponse(body: unknown): SplashRemoteModel[] {
  if (!body || typeof body !== 'object') return []
  const data = (body as { data?: unknown }).data
  if (!Array.isArray(data)) return []

  const results: SplashRemoteModel[] = []
  for (const raw of data) {
    if (!raw || typeof raw !== 'object') continue
    const entry = raw as Record<string, unknown>
    const id = entry.id
    if (typeof id !== 'string' || !id.trim()) continue

    const name =
      typeof entry.name === 'string' && entry.name.trim() ? entry.name : id
    const ownedBy =
      typeof entry.owned_by === 'string' && entry.owned_by.trim()
        ? entry.owned_by
        : undefined
    const rawCtx =
      entry.context_length ?? entry.max_model_len ?? entry.ctx_len
    const ctxNum = Number(rawCtx)
    const contextLength =
      Number.isInteger(ctxNum) && ctxNum > 0 ? ctxNum : undefined

    const capabilities: string[] = ['tools']
    const modalities = Array.isArray(entry.input_modalities)
      ? entry.input_modalities
      : []
    if (
      modalities.some(
        (m) => typeof m === 'string' && m.toLowerCase() === 'image'
      )
    ) {
      capabilities.push('vision')
    }

    results.push({ id, name, ownedBy, contextLength, capabilities })
  }
  return results
}

/**
 * Merge Jan-managed models with live models reported by Splash.
 * Managed entries keep their disk metadata/name/size, while missing
 * capabilities are enriched from the running server.
 */
export function mergeCatalogModels<
  T extends { id: string; capabilities?: string[] },
>(managed: T[], remote: T[]): T[] {
  const remoteById = new Map(remote.map((m) => [m.id, m]))
  const matchedRemoteIds = new Set<string>()
  const merged = managed.map((local) => {
    const live =
      remoteById.get(local.id) ??
      (!local.id.startsWith('local/')
        ? remoteById.get(`local/${local.id}`)
        : undefined)
    if (!live) return local
    matchedRemoteIds.add(live.id)
    const caps = new Set([...(local.capabilities ?? []), ...(live.capabilities ?? [])])
    return caps.size > 0
      ? { ...local, capabilities: Array.from(caps) }
      : local
  })
  const localIds = new Set(managed.map((m) => m.id))
  for (const r of remote) {
    if (!localIds.has(r.id) && !matchedRemoteIds.has(r.id)) merged.push(r)
  }
  return merged
}

/**
 * Match a Jan model ID against live models returned by Splash `/v1/models`.
 * Accepts exact matches and the documented `local/<modelId>` prefix contract.
 */
export function findServedModel(
  modelId: string,
  remote: SplashRemoteModel[]
): SplashRemoteModel | undefined {
  const exact = remote.find((m) => m.id === modelId)
  if (exact) return exact
  if (!modelId.startsWith('local/')) {
    return remote.find((m) => m.id === `local/${modelId}`)
  }
  return undefined
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value))
}

function toFiniteNumber(value: unknown): number | undefined {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : undefined
  }
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return undefined
    const parsed = Number(trimmed)
    return Number.isFinite(parsed) ? parsed : undefined
  }
  return undefined
}

function parseJsonSchemaObject(raw: unknown): Record<string, unknown> | undefined {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    return raw as Record<string, unknown>
  }
  if (typeof raw !== 'string') return undefined
  const trimmed = raw.trim()
  if (!trimmed) return undefined
  try {
    const parsed: unknown = JSON.parse(trimmed)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : undefined
  } catch {
    return undefined
  }
}

/**
 * Normalize an OpenAI-compatible chat request payload for Splash's documented
 * sampling contract (`docs/api.md`):
 * - maps `repeat_penalty` -> numeric `repetition_penalty`
 * - maps `json_schema` -> OpenAI `response_format` when unset
 * - clamps supported sampler ranges so Splash does not reject with HTTP 400
 * - strips unsupported llama.cpp-only sampler keys
 */
export function normalizeSplashRequest(
  input: Record<string, unknown>
): Record<string, unknown> {
  const out: Record<string, unknown> = {}

  for (const [key, value] of Object.entries(input)) {
    if (value === undefined || UNSUPPORTED_REQUEST_KEYS.has(key)) continue
    out[key] = value
  }

  // Translate Jan's llama.cpp-style name to Splash's documented field name.
  if (out.repetition_penalty !== undefined) {
    const rep = toFiniteNumber(out.repetition_penalty)
    if (rep === undefined || rep <= 0) delete out.repetition_penalty
    else out.repetition_penalty = rep
  } else if (input.repeat_penalty !== undefined) {
    const rep = toFiniteNumber(input.repeat_penalty)
    if (rep !== undefined && rep > 0) out.repetition_penalty = rep
  }

  if (out.response_format === undefined && input.json_schema !== undefined) {
    const schema = parseJsonSchemaObject(input.json_schema)
    if (schema) {
      out.response_format = {
        type: 'json_schema',
        json_schema: {
          name: 'response',
          schema,
        },
      }
    }
  }

  if (out.temperature !== undefined) {
    const temp = toFiniteNumber(out.temperature)
    if (temp !== undefined) out.temperature = clamp(temp, 0, 2)
    else delete out.temperature
  }

  if (out.top_p !== undefined) {
    const topP = toFiniteNumber(out.top_p)
    if (topP !== undefined && topP > 0) out.top_p = clamp(topP, Number.EPSILON, 1)
    else delete out.top_p
  }

  if (out.top_k !== undefined) {
    const topK = toFiniteNumber(out.top_k)
    if (topK !== undefined) {
      const truncated = Math.trunc(topK)
      out.top_k = truncated < -1 ? -1 : truncated
    } else {
      delete out.top_k
    }
  }

  if (out.min_p !== undefined) {
    const minP = toFiniteNumber(out.min_p)
    if (minP !== undefined) out.min_p = clamp(minP, 0, 1)
    else delete out.min_p
  }

  for (const key of ['presence_penalty', 'frequency_penalty'] as const) {
    if (out[key] !== undefined) {
      const val = toFiniteNumber(out[key])
      if (val !== undefined) out[key] = clamp(val, -2, 2)
      else delete out[key]
    }
  }

  return out
}

/**
 * Parse a single SSE line from a Splash streaming response.
 * Tolerates CRLF, missing space after `data:`, keep-alive comments, and `error:` events.
 */
export function parseSseLine(rawLine: string): ParsedSseLine {
  const line = rawLine.trim()
  if (
    !line ||
    line.startsWith(':') ||
    line.startsWith('event:') ||
    line.startsWith('id:') ||
    line.startsWith('retry:')
  ) {
    return { kind: 'ignore' }
  }
  if (line === '[DONE]' || line === 'data: [DONE]' || line === 'data:[DONE]') {
    return { kind: 'done' }
  }
  if (line.startsWith('data:')) {
    const payload = line.slice(5).trim()
    if (!payload || payload === '[DONE]') return { kind: 'done' }
    return { kind: 'chunk', data: JSON.parse(payload) }
  }
  if (line.startsWith('error:')) {
    const payload = line.slice(6).trim()
    try {
      const parsed = JSON.parse(payload) as { message?: string; error?: { message?: string } }
      return {
        kind: 'error',
        message: parsed.error?.message ?? parsed.message ?? payload,
      }
    } catch {
      return { kind: 'error', message: payload || 'Splash stream error' }
    }
  }
  return { kind: 'ignore' }
}

/** Extract a concise error message from a failed HTTP response body. */
export function extractErrorMessage(status: number, bodyText: string): string {
  const trimmed = bodyText.trim()
  if (trimmed) {
    try {
      const parsed = JSON.parse(trimmed) as {
        error?: { message?: string } | string
        message?: string
      }
      if (typeof parsed.error === 'string' && parsed.error) {
        return `Splash API error (${status}): ${parsed.error}`
      }
      if (
        parsed.error &&
        typeof parsed.error === 'object' &&
        typeof parsed.error.message === 'string' &&
        parsed.error.message
      ) {
        return `Splash API error (${status}): ${parsed.error.message}`
      }
      if (typeof parsed.message === 'string' && parsed.message) {
        return `Splash API error (${status}): ${parsed.message}`
      }
    } catch {
      // fall through to raw text
    }
    return `Splash API error (${status}): ${trimmed.slice(0, 400)}`
  }
  return `Splash API error (${status})`
}

/**
 * Combine an idle timeout with an optional external AbortController without
 * relying on `AbortSignal.any()` (missing on older WebKit/JavaScriptCore).
 */
export function createCombinedAbort(
  timeoutMs: number,
  external?: AbortController
): {
  signal: AbortSignal
  reset: () => void
  dispose: () => void
} {
  const controller = new AbortController()
  let timer: ReturnType<typeof setTimeout> | undefined

  const arm = () => {
    if (timer) clearTimeout(timer)
    if (timeoutMs > 0) {
      timer = setTimeout(
        () => controller.abort(new Error(`Splash request timed out after ${Math.round(timeoutMs / 1000)}s`)),
        timeoutMs
      )
    }
  }

  const onExternalAbort = () => {
    controller.abort(external?.signal.reason)
  }

  if (external?.signal) {
    if (external.signal.aborted) {
      onExternalAbort()
    } else {
      external.signal.addEventListener('abort', onExternalAbort, { once: true })
    }
  }

  arm()

  return {
    signal: controller.signal,
    reset: arm,
    dispose: () => {
      if (timer) clearTimeout(timer)
      external?.signal?.removeEventListener('abort', onExternalAbort)
    },
  }
}
