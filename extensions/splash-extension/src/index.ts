/**
 * Splash Extension - macOS Apple Silicon built-in inference provider.
 *
 * Manages local Splash models in `splash/models/<id>/model.yml` (both GGUF
 * files and MLX safetensors directories) with download, import, delete, rename,
 * and capability detection, while routing inference to a local Splash server
 * (`splash serve`, OpenAI-compatible HTTP API).
 */

import {
  AIEngine,
  AppEvent,
  DownloadEvent,
  ServiceKeys,
  events,
  fs,
  getJanDataFolderPath,
  joinPath,
  logger,
  type DownloadService,
  type ImportOptions,
  type InternalExtensionContext,
  type LocalModelProps,
  type LoopbackFetch,
  type ServiceRegistry,
  type SessionInfo,
  type SettingComponentProps,
  type SplashService,
  type UnloadResult,
  type chatCompletion,
  type chatCompletionChunk,
  type chatCompletionRequest,
  type modelInfo,
} from '@janhq/core'

import {
  DEFAULT_SPLASH_BASE_URL,
  DEFAULT_SPLASH_CTX_LEN,
  DEFAULT_SPLASH_TIMEOUT_S,
  SPLASH_MODELS_PREFIX,
  buildAuthHeaders,
  createCombinedAbort,
  detectModelFormat,
  extractErrorMessage,
  findServedModel,
  formatServeCommand,
  formatUnavailableError,
  hasUrlScheme,
  isAbsoluteModelPath,
  isHttpsUrl,
  isManagedSubpath,
  isSafeRelativeFilePath,
  isValidModelId,
  mergeCatalogModels,
  normalizeBaseUrl,
  normalizeSplashRequest,
  originFromBaseUrl,
  parseHealthResponse,
  parseModelsResponse,
  parseSseLine,
  portFromBaseUrl,
  safeFileNameFromUrl,
  shellQuote,
  type SplashHealthStatus,
  type SplashRemoteModel,
} from './client'

const SETTINGS_KEY = '@janhq/splash-extension'
const PROBE_TIMEOUT_MS = 2000

const VISION_ARCH_RE =
  /(vl|vlm|vision|llava|idefics|fuyu|paligemma|clip|siglip)/i
const TOOL_TEMPLATE_RE =
  /(tool_calls?|function_call|tool_use|\{%[^\n]*(tool|function))/i

interface SplashModelConfig {
  model_path: string
  name?: string
  size_bytes?: number
  embedding?: boolean
  imported?: boolean
  mmproj_path?: string
  spec_draft_path?: string
  capabilities?: string[]
  format?: 'gguf' | 'mlx' | 'unknown'
}

interface ActiveSession {
  session: SessionInfo
  ctxSize: number
}

interface SecretSettingsStore {
  get<T extends string>(key: string): Promise<T | undefined>
  set(key: string, value: string): Promise<void>
  onDidChange?: (
    listener: (change: { key: string; value: unknown }) => void
  ) => { dispose: () => void }
}

function dirOf(filePath: string): string {
  const idx = filePath.lastIndexOf('/')
  return idx > 0 ? filePath.slice(0, idx) : filePath
}

function omitApiKeySetting(
  settings: SettingComponentProps[]
): SettingComponentProps[] {
  return settings.filter((setting) => setting.key !== 'api_key')
}

export async function activate(ctx: InternalExtensionContext): Promise<void> {
  const engine = new SplashExtension(
    ctx.internal.services,
    ctx.internal.loopbackFetch,
    ctx.settings
  )
  ctx.subscriptions.add(ctx.internal.engines.register(engine))
  const service: SplashService = {
    getModelProps: (modelId) => engine.getModelProps(modelId),
    unload: (modelId) => engine.unload(modelId),
    findSession: (modelId) => engine.findSession(modelId),
    getEndpoint: () => engine.getEndpoint(),
    normalizeRequest: (input) => normalizeSplashRequest(input),
  }
  ctx.subscriptions.add(
    ctx.internal.services.provide(ServiceKeys.Splash, service)
  )
  if (ctx.settings.onDidChange) {
    ctx.subscriptions.add(
      ctx.settings.onDidChange((change) => {
        if (change.key === 'api_key') {
          engine.setApiKey(typeof change.value === 'string' ? change.value : '')
        }
      })
    )
  }
  await engine
    .start()
    .catch((error: unknown) => ctx.log.error('Splash startup failed:', error))
}

export default class SplashExtension extends AIEngine {
  readonly provider: string = 'splash'
  readonly providerId: string = 'splash'
  autoUnload: boolean = true
  timeout: number = DEFAULT_SPLASH_TIMEOUT_S

  private config: Record<string, unknown> = {}
  private providerPath: string | null = null
  private sessions = new Map<string, ActiveSession>()
  private loadingModels = new Map<string, Promise<SessionInfo>>()
  private remoteCache = new Map<string, SplashRemoteModel>()

  constructor(
    private readonly services: Pick<ServiceRegistry, 'get'>,
    private readonly loopbackFetch: LoopbackFetch,
    private readonly secretSettings?: SecretSettingsStore
  ) {
    super()
  }

  async start(): Promise<void> {
    const legacyApiKey = this.readLegacyApiKeyFromLocalStorage()

    // Migrate any legacy plaintext api_key to the OS keyring BEFORE scrubbing
    // localStorage, so a keyring failure never drops the user's key.
    let apiKey = ''
    let canScrubLegacy = !legacyApiKey
    if (this.secretSettings) {
      try {
        const storedSecret = await this.secretSettings.get<string>('api_key')
        if (storedSecret) {
          apiKey = storedSecret
          canScrubLegacy = true
        } else if (legacyApiKey) {
          await this.secretSettings.set('api_key', legacyApiKey)
          apiKey = legacyApiKey
          canScrubLegacy = true
        }
      } catch (err) {
        logger.warn('Failed to access Splash API key in keyring:', err)
        apiKey = legacyApiKey
      }
    } else {
      apiKey = legacyApiKey
    }

    const defaults = omitApiKeySetting(structuredClone(SETTINGS))
    this.registerSettings(defaults, canScrubLegacy)

    const loaded: Record<string, unknown> = {}
    for (const item of defaults) {
      loaded[item.key] = await this.getSetting(
        item.key,
        item.controllerProps.value
      )
    }
    loaded.api_key = apiKey

    this.config = loaded
    this.applyDerivedConfig()
    await this.getProviderPath()
    logger.info('Splash provider registered at', this.baseUrl())
  }

  setApiKey(apiKey: string): void {
    this.config.api_key = apiKey.trim()
  }

  private readLegacyApiKeyFromLocalStorage(): string {
    const entry = this.readSettings().find((item) => item.key === 'api_key')
    const raw = entry?.controllerProps?.value
    return typeof raw === 'string' ? raw.trim() : ''
  }

  getEndpoint(): { baseUrl: string; apiKey: string } {
    return { baseUrl: this.baseUrl(), apiKey: this.apiKey() }
  }

  private baseUrl(): string {
    return normalizeBaseUrl(
      typeof this.config.base_url === 'string'
        ? this.config.base_url
        : DEFAULT_SPLASH_BASE_URL
    )
  }

  private apiKey(): string {
    return typeof this.config.api_key === 'string'
      ? this.config.api_key.trim()
      : ''
  }

  private defaultCtxLen(): number {
    const n = Number(this.config.ctx_len)
    return Number.isInteger(n) && n > 0 ? n : DEFAULT_SPLASH_CTX_LEN
  }

  private applyDerivedConfig(): void {
    this.autoUnload = this.config.auto_unload !== false
    const t = Number(this.config.timeout)
    this.timeout = Number.isFinite(t) && t > 0 ? t : DEFAULT_SPLASH_TIMEOUT_S
  }

  async getProviderPath(): Promise<string> {
    if (!this.providerPath) {
      this.providerPath = await joinPath([
        await getJanDataFolderPath(),
        'splash',
      ])
    }
    return this.providerPath
  }

  private async modelsDir(): Promise<string> {
    return joinPath([await this.getProviderPath(), 'models'])
  }

  private async resolveModelPath(modelPath: string): Promise<string> {
    return isAbsoluteModelPath(modelPath)
      ? modelPath
      : joinPath([await getJanDataFolderPath(), modelPath])
  }

  private registerSettings(
    settings: SettingComponentProps[],
    scrubLegacyApiKey: boolean
  ): void {
    for (const s of settings) {
      s.extensionName = SETTINGS_KEY
    }
    try {
      const saved = this.readSettings()
      for (const s of settings) {
        const prev = saved.find((item) => item.key === s.key)
        if (prev?.controllerProps?.value !== undefined) {
          s.controllerProps.value = prev.controllerProps.value
        }
      }
      const next = omitApiKeySetting(settings)
      if (!scrubLegacyApiKey) {
        const legacy = saved.find((item) => item.key === 'api_key')
        if (legacy) next.push(legacy)
      }
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(next))
    } catch (err) {
      logger.error('Failed to register Splash settings:', err)
    }
  }

  private readSettings(): SettingComponentProps[] {
    try {
      const raw: unknown = JSON.parse(
        localStorage.getItem(SETTINGS_KEY) ?? '[]'
      )
      return Array.isArray(raw) ? (raw as SettingComponentProps[]) : []
    } catch (err) {
      logger.warn('Failed to read Splash settings:', err)
      return []
    }
  }

  override async getSettings(): Promise<SettingComponentProps[]> {
    const stored = this.readSettings()
    const base = stored.length > 0 ? stored : structuredClone(SETTINGS)
    return omitApiKeySetting(base)
  }

  override async updateSettings(
    componentProps: Partial<SettingComponentProps>[]
  ): Promise<void> {
    const apiKeyPatch = componentProps.find((p) => p.key === 'api_key')
    if (apiKeyPatch?.controllerProps) {
      const nextApiKey =
        typeof apiKeyPatch.controllerProps.value === 'string'
          ? apiKeyPatch.controllerProps.value.trim()
          : ''
      if (this.secretSettings) {
        await this.secretSettings.set('api_key', nextApiKey)
      }
      this.config.api_key = nextApiKey
    }

    const current = await this.getSettings()
    const updated = current.map((setting) => {
      const patch = componentProps.find((p) => p.key === setting.key)
      if (patch?.controllerProps) {
        return {
          ...setting,
          controllerProps: {
            ...setting.controllerProps,
            value: patch.controllerProps.value,
          },
        } as SettingComponentProps
      }
      return setting
    })
    const persisted = omitApiKeySetting(updated)
    if (!apiKeyPatch?.controllerProps) {
      const pendingLegacy = this.readSettings().find(
        (item) => item.key === 'api_key'
      )
      if (pendingLegacy) persisted.push(pendingLegacy)
    }
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(persisted))
    for (const s of persisted) {
      this.config[s.key] = s.controllerProps.value
    }
    this.applyDerivedConfig()
  }

  private async readModelConfig(
    modelId: string
  ): Promise<SplashModelConfig | null> {
    if (!isValidModelId(modelId)) return null
    const configPath = await joinPath([
      await this.modelsDir(),
      modelId,
      'model.yml',
    ])
    if (!(await fs.existsSync(configPath))) return null
    return fs.readYaml<SplashModelConfig>(configPath)
  }

  private async collectManagedModelIds(): Promise<string[]> {
    const root = (await this.modelsDir()).replace(/\/+$/, '')
    if (!(await fs.existsSync(root))) {
      await fs.mkdir(root)
      return []
    }
    const ids: string[] = []
    const stack = [root]
    while (stack.length > 0) {
      const dir = stack.pop()!
      const yaml = await joinPath([dir, 'model.yml'])
      if (await fs.existsSync(yaml)) {
        const id = dir.slice(root.length + 1)
        if (isValidModelId(id)) ids.push(id)
        continue
      }
      const children = await fs.readdirSync(dir)
      for (const child of children) {
        const stat = await fs.fileStat(child).catch(() => null)
        if (stat?.isDirectory) stack.push(child)
      }
    }
    return ids
  }

  private async probeHealth(timeoutMs = PROBE_TIMEOUT_MS): Promise<SplashHealthStatus> {
    const abort = createCombinedAbort(timeoutMs)
    try {
      const res = await this.loopbackFetch(
        `${originFromBaseUrl(this.baseUrl())}/health`,
        {
          method: 'GET',
          headers: buildAuthHeaders(this.apiKey()),
          signal: abort.signal,
        }
      )
      const body = await res.json().catch(() => null)
      return parseHealthResponse(res.status, body)
    } catch (err) {
      return {
        healthy: false,
        code: 'error',
        detail: err instanceof Error ? err.message : String(err),
      }
    } finally {
      abort.dispose()
    }
  }

  private async fetchRemoteModels(
    timeoutMs = PROBE_TIMEOUT_MS
  ): Promise<SplashRemoteModel[] | null> {
    const abort = createCombinedAbort(timeoutMs)
    try {
      const res = await this.loopbackFetch(`${this.baseUrl()}/models`, {
        method: 'GET',
        headers: buildAuthHeaders(this.apiKey()),
        signal: abort.signal,
      })
      if (!res.ok) return null
      const parsed = parseModelsResponse(await res.json().catch(() => null))
      this.remoteCache = new Map(parsed.map((m) => [m.id, m]))
      return parsed
    } catch {
      return null
    } finally {
      abort.dispose()
    }
  }

  private toModelInfo(id: string, cfg: SplashModelConfig): modelInfo {
    const capabilities = [...(cfg.capabilities ?? [])]
    if (cfg.mmproj_path && !capabilities.includes('vision')) {
      capabilities.push('vision')
    }
    return {
      id,
      name: cfg.name ?? id,
      providerId: this.provider,
      port: portFromBaseUrl(this.baseUrl()),
      sizeBytes: cfg.size_bytes ?? 0,
      embedding: cfg.embedding ?? false,
      imported: cfg.imported ?? false,
      capabilities: capabilities.length > 0 ? capabilities : undefined,
    }
  }

  private remoteToModelInfo(remote: SplashRemoteModel): modelInfo {
    return {
      id: remote.id,
      name: remote.name,
      providerId: this.provider,
      port: portFromBaseUrl(this.baseUrl()),
      sizeBytes: 0,
      embedding: false,
      capabilities:
        remote.capabilities.length > 0 ? [...remote.capabilities] : undefined,
    }
  }

  override async list(): Promise<modelInfo[]> {
    const ids = await this.collectManagedModelIds()
    const managed: modelInfo[] = []
    for (const id of ids) {
      try {
        const cfg = await this.readModelConfig(id)
        if (cfg) managed.push(this.toModelInfo(id, cfg))
      } catch (err) {
        logger.warn(`Failed to read Splash model.yml for ${id}:`, err)
      }
    }

    const remote = await this.fetchRemoteModels()
    const remoteInfos = (remote ?? []).map((m) => this.remoteToModelInfo(m))
    return mergeCatalogModels(managed, remoteInfos)
  }

  private findCachedRemote(modelId: string): SplashRemoteModel | undefined {
    return findServedModel(modelId, Array.from(this.remoteCache.values()))
  }

  override async get(modelId: string): Promise<modelInfo | undefined> {
    const cfg = await this.readModelConfig(modelId)
    if (cfg) return this.toModelInfo(modelId, cfg)
    const cached = this.findCachedRemote(modelId)
    if (cached) return this.remoteToModelInfo(cached)
    const remote = await this.fetchRemoteModels()
    const match = remote ? findServedModel(modelId, remote) : undefined
    return match ? this.remoteToModelInfo(match) : undefined
  }

  async getModelContextLimit(modelId: string): Promise<number | undefined> {
    const live = this.findCachedRemote(modelId)
    if (live?.contextLength) return live.contextLength

    const cfg = await this.readModelConfig(modelId)
    if (!cfg) return undefined
    const absPath = await this.resolveModelPath(cfg.model_path)
    const stat = await fs.fileStat(absPath).catch(() => null)
    const modelDir = stat?.isDirectory ? absPath : dirOf(absPath)
    const configJsonPath = await joinPath([modelDir, 'config.json'])
    if (!(await fs.existsSync(configJsonPath))) return undefined

    try {
      const parsed = JSON.parse(await fs.readFileSync(configJsonPath)) as {
        max_position_embeddings?: number
        text_config?: { max_position_embeddings?: number }
      }
      const limit = Number(
        parsed.text_config?.max_position_embeddings ??
          parsed.max_position_embeddings
      )
      return Number.isInteger(limit) && limit > 0 ? limit : undefined
    } catch {
      return undefined
    }
  }

  async getModelProps(modelId: string): Promise<LocalModelProps | undefined> {
    const active = this.sessions.get(modelId)
    const remote = this.findCachedRemote(modelId)
    if (!active && !remote) return undefined

    const nCtx = active?.ctxSize ?? remote?.contextLength ?? this.defaultCtxLen()
    return {
      nCtx,
      modelAlias: active?.session.model_id ?? remote?.id ?? modelId,
      ...(remote?.capabilities.includes('vision')
        ? { modalities: { vision: true, video: false, audio: false } }
        : {}),
    }
  }

  async findSession(modelId: string): Promise<SessionInfo | null> {
    return this.sessions.get(modelId)?.session ?? null
  }

  override async getLoadedModels(): Promise<string[]> {
    return Array.from(this.sessions.keys())
  }

  override async load(
    modelId: string,
    overrideSettings?: Record<string, unknown>,
    isEmbedding = false,
    bypassAutoUnload = false
  ): Promise<SessionInfo> {
    const existing = this.sessions.get(modelId)
    if (existing) return existing.session

    const inflight = this.loadingModels.get(modelId)
    if (inflight) return inflight

    const task = this.performLoad(
      modelId,
      overrideSettings,
      isEmbedding,
      bypassAutoUnload
    )
    this.loadingModels.set(modelId, task)
    try {
      return await task
    } finally {
      this.loadingModels.delete(modelId)
    }
  }

  private async performLoad(
    modelId: string,
    overrideSettings?: Record<string, unknown>,
    isEmbedding = false,
    bypassAutoUnload = false
  ): Promise<SessionInfo> {
    const baseUrl = this.baseUrl()
    const cfg = await this.readModelConfig(modelId)
    const resolvedPath = cfg ? await this.resolveModelPath(cfg.model_path) : undefined
    const targetOpts = {
      modelId,
      modelPath: resolvedPath,
      mmprojPath: cfg?.mmproj_path
        ? await this.resolveModelPath(cfg.mmproj_path)
        : undefined,
      specDraftPath: cfg?.spec_draft_path
        ? await this.resolveModelPath(cfg.spec_draft_path)
        : undefined,
      port: portFromBaseUrl(baseUrl),
      hasApiKey: this.apiKey().length > 0,
    }

    const remote = await this.fetchRemoteModels(PROBE_TIMEOUT_MS)
    if (!remote) {
      const health = await this.probeHealth(PROBE_TIMEOUT_MS)
      if (health.code === 'engine_exit_overdue' || health.code === 'engine_recovering') {
        throw new Error(health.detail ?? 'Splash engine is unavailable.')
      }
      throw new Error(formatUnavailableError(baseUrl, targetOpts))
    }

    if (remote.length === 0) {
      const cmd = resolvedPath
        ? formatServeCommand(modelId, resolvedPath, targetOpts)
        : `splash serve --model ${shellQuote(modelId)}`
      throw new Error(
        `Splash at ${baseUrl} is running, but /v1/models returned no models. ` +
          `Start Splash with a model using: ${cmd}`
      )
    }

    const remoteMatch = findServedModel(modelId, remote)
    if (!remoteMatch) {
      const serving = remote.map((m) => m.id).join(', ')
      const cmd = resolvedPath
        ? formatServeCommand(modelId, resolvedPath, targetOpts)
        : `splash serve --model ${shellQuote(modelId)}`
      throw new Error(
        `Splash at ${baseUrl} is currently serving [${serving}], not "${modelId}". ` +
          `Restart Splash with: ${cmd}`
      )
    }

    if (this.autoUnload && !isEmbedding && !bypassAutoUnload) {
      this.sessions.clear()
    }

    const rawCtx = overrideSettings?.ctx_len ?? overrideSettings?.ctx_size
    const parsedCtx = Number(rawCtx)
    const ctxSize =
      Number.isInteger(parsedCtx) && parsedCtx > 0
        ? parsedCtx
        : remoteMatch.contextLength ?? this.defaultCtxLen()

    const session: SessionInfo = {
      pid: 0,
      port: portFromBaseUrl(baseUrl),
      model_id: remoteMatch.id,
      is_embedding: isEmbedding,
      api_key: this.apiKey(),
    }
    this.sessions.set(modelId, { session, ctxSize })
    return session
  }

  override async unload(modelId: string): Promise<UnloadResult> {
    if (!this.sessions.delete(modelId)) {
      return {
        success: false,
        error: `No active Splash session found for model: ${modelId}`,
      }
    }
    return { success: true }
  }

  override async chat(
    opts: chatCompletionRequest,
    abortController?: AbortController
  ): Promise<chatCompletion | AsyncIterable<chatCompletionChunk>> {
    const url = `${this.baseUrl()}/chat/completions`
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...buildAuthHeaders(this.apiKey()),
    }
    const payload = normalizeSplashRequest(
      opts as unknown as Record<string, unknown>
    )
    const active =
      typeof opts.model === 'string' ? this.sessions.get(opts.model) : undefined
    if (active) {
      payload.model = active.session.model_id
    }
    const body = JSON.stringify(payload)

    if (opts.stream) {
      return this.streamChat(url, headers, body, abortController)
    }

    const abort = createCombinedAbort(this.timeout * 1000, abortController)
    try {
      const response = await this.loopbackFetch(url, {
        method: 'POST',
        headers,
        body,
        signal: abort.signal,
      })
      if (!response.ok) {
        const text = await response.text().catch(() => '')
        throw new Error(extractErrorMessage(response.status, text))
      }
      return (await response.json()) as chatCompletion
    } finally {
      abort.dispose()
    }
  }

  private async *streamChat(
    url: string,
    headers: HeadersInit,
    body: string,
    abortController?: AbortController
  ): AsyncIterable<chatCompletionChunk> {
    const abort = createCombinedAbort(this.timeout * 1000, abortController)
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined

    try {
      const response = await this.loopbackFetch(url, {
        method: 'POST',
        headers,
        body,
        signal: abort.signal,
      })
      if (!response.ok) {
        const text = await response.text().catch(() => '')
        throw new Error(extractErrorMessage(response.status, text))
      }
      if (!response.body) {
        throw new Error('Splash streaming response body is empty')
      }

      reader = response.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        // Reset idle timeout on every chunk received.
        abort.reset()
        buffer += decoder.decode(value, { stream: true })

        const lines = buffer.split(/\r?\n/)
        buffer = lines.pop() ?? ''

        for (const line of lines) {
          const parsed = parseSseLine(line)
          if (parsed.kind === 'done') return
          if (parsed.kind === 'error') throw new Error(parsed.message)
          if (parsed.kind === 'chunk') {
            yield parsed.data as chatCompletionChunk
          }
        }
      }

      // Flush trailing bytes + final buffered line when server omits trailing newline.
      buffer += decoder.decode()
      if (buffer.trim()) {
        const parsed = parseSseLine(buffer)
        if (parsed.kind === 'error') throw new Error(parsed.message)
        if (parsed.kind === 'chunk') yield parsed.data as chatCompletionChunk
      }
    } finally {
      reader?.releaseLock()
      abort.dispose()
    }
  }

  private downloads(): DownloadService {
    const service = this.services.get(ServiceKeys.Downloads)
    if (!service) throw new Error('Downloads service is not available')
    return service
  }

  private taskId(modelId: string): string {
    const clean = modelId.includes('.')
      ? modelId.slice(0, modelId.indexOf('.'))
      : modelId
    return `${this.provider}/${clean}`
  }

  // Download events are keyed by modelId in the shared download store, and
  // Splash shares GGUF quant ids with llama.cpp (and MLX repo ids with the
  // MLX engine). Namespace the event id so progress, completion, and cancel
  // state for one engine never collide with another engine's same-id model.
  // AppEvent.onModelImported keeps the bare modelId: it identifies the model.
  private downloadEventId(modelId: string): string {
    return `${this.provider}/${modelId}`
  }

  override async import(modelId: string, opts: ImportOptions): Promise<void> {
    if (!isValidModelId(modelId)) {
      throw new Error(
        `Invalid modelId: ${modelId}. Only alphanumeric and / _ - . characters are allowed.`
      )
    }

    const modelDir = await joinPath([await this.modelsDir(), modelId])
    const configPath = await joinPath([modelDir, 'model.yml'])
    if (await fs.existsSync(configPath)) {
      throw new Error(`Model ${modelId} already exists`)
    }

    if (isHttpsUrl(opts.modelPath)) {
      await this.importFromHttps(modelId, modelDir, configPath, opts)
      return
    }
    if (hasUrlScheme(opts.modelPath)) {
      throw new Error('Only https:// model downloads are supported.')
    }

    await this.importFromLocalPath(modelId, modelDir, configPath, opts)
  }

  private async importFromHttps(
    modelId: string,
    modelDir: string,
    configPath: string,
    opts: ImportOptions
  ): Promise<void> {
    const format = detectModelFormat(opts.modelPath)
    const fallbackName = format === 'mlx' ? 'model.safetensors' : 'model.gguf'
    const mainFile = safeFileNameFromUrl(opts.modelPath, fallbackName)
    const seenFiles = new Set<string>([mainFile])
    const relMain = `${SPLASH_MODELS_PREFIX}${modelId}/${mainFile}`
    const absMain = await joinPath([modelDir, mainFile])

    const items: Array<{
      url: string
      save_path: string
      model_id: string
      sha256?: string
      size?: number
    }> = [
      {
        url: opts.modelPath,
        save_path: absMain,
        model_id: modelId,
        ...(opts.modelSha256 ? { sha256: opts.modelSha256 } : {}),
        ...(opts.modelSize ? { size: opts.modelSize } : {}),
      },
    ]

    let relMmproj: string | undefined
    if (opts.mmprojPath) {
      if (!isHttpsUrl(opts.mmprojPath)) {
        throw new Error('Only https:// mmproj sidecar downloads are supported.')
      }
      const mmFile = safeFileNameFromUrl(opts.mmprojPath, 'mmproj.gguf')
      if (seenFiles.has(mmFile)) {
        throw new Error(`Duplicate download filename: ${mmFile}`)
      }
      seenFiles.add(mmFile)
      relMmproj = `${SPLASH_MODELS_PREFIX}${modelId}/${mmFile}`
      items.push({
        url: opts.mmprojPath,
        save_path: await joinPath([modelDir, mmFile]),
        model_id: modelId,
        ...(opts.mmprojSha256 ? { sha256: opts.mmprojSha256 } : {}),
        ...(opts.mmprojSize ? { size: opts.mmprojSize } : {}),
      })
    }

    let relDraft: string | undefined
    if (opts.specDraftPath) {
      if (!isHttpsUrl(opts.specDraftPath)) {
        throw new Error('Only https:// draft model sidecar downloads are supported.')
      }
      const draftFile = safeFileNameFromUrl(opts.specDraftPath, 'draft.gguf')
      if (seenFiles.has(draftFile)) {
        throw new Error(`Duplicate download filename: ${draftFile}`)
      }
      seenFiles.add(draftFile)
      relDraft = `${SPLASH_MODELS_PREFIX}${modelId}/${draftFile}`
      items.push({
        url: opts.specDraftPath,
        save_path: await joinPath([modelDir, draftFile]),
        model_id: modelId,
      })
    }

    if (opts.files?.length) {
      for (const file of opts.files) {
        if (!isHttpsUrl(file.url)) {
          throw new Error(`Only https:// sidecar downloads are supported: ${file.filename}`)
        }
        if (!isSafeRelativeFilePath(file.filename)) {
          throw new Error(`Unsafe sidecar filename: ${file.filename}`)
        }
        if (seenFiles.has(file.filename)) {
          throw new Error(`Duplicate download filename: ${file.filename}`)
        }
        seenFiles.add(file.filename)
        items.push({
          url: file.url,
          save_path: await joinPath([modelDir, file.filename]),
          model_id: modelId,
          ...(file.sha256 ? { sha256: file.sha256 } : {}),
          ...(file.size ? { size: file.size } : {}),
        })
      }
    }

    try {
      await this.downloads().downloadFiles(
        items,
        this.taskId(modelId),
        (transferred, total) => {
          events.emit(DownloadEvent.onFileDownloadUpdate, {
            modelId: this.downloadEventId(modelId),
            percent: total > 0 ? transferred / total : 0,
            size: { transferred, total },
            downloadType: 'Model',
          })
        }
      )
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      if (message.includes('cancelled') || message.includes('aborted')) {
        events.emit(DownloadEvent.onFileDownloadStopped, {
          modelId: this.downloadEventId(modelId),
          downloadType: 'Model',
        })
        return
      }
      events.emit(DownloadEvent.onFileDownloadError, {
        modelId: this.downloadEventId(modelId),
        downloadType: 'Model',
        error: message,
      })
      throw error
    }

    const capabilities = await this.detectCapabilities(absMain, !!relMmproj)
    const modelConfig: SplashModelConfig = {
      model_path: relMain,
      name: modelId,
      size_bytes:
        (opts.modelSize ?? 0) +
        (opts.mmprojSize ?? 0) +
        (opts.files?.reduce((sum, f) => sum + (f.size ?? 0), 0) ?? 0),
      format,
      imported: false,
      ...(relMmproj ? { mmproj_path: relMmproj } : {}),
      ...(relDraft ? { spec_draft_path: relDraft } : {}),
      ...(capabilities.length > 0 ? { capabilities } : {}),
    }

    await fs.mkdir(modelDir)
    await fs.writeYaml(configPath, modelConfig)

    events.emit(AppEvent.onModelImported, {
      modelId,
      modelPath: relMain,
      size_bytes: modelConfig.size_bytes,
      capabilities,
    })
    events.emit(DownloadEvent.onFileDownloadAndVerificationSuccess, {
      modelId: this.downloadEventId(modelId),
      downloadType: 'Model',
    })
  }

  private async importFromLocalPath(
    modelId: string,
    modelDir: string,
    configPath: string,
    opts: ImportOptions
  ): Promise<void> {
    if (!(await fs.existsSync(opts.modelPath))) {
      throw new Error(`Model path not found: ${opts.modelPath}`)
    }
    if (opts.mmprojPath && hasUrlScheme(opts.mmprojPath)) {
      throw new Error(`Local mmproj path cannot be a URL: ${opts.mmprojPath}`)
    }
    if (opts.specDraftPath && hasUrlScheme(opts.specDraftPath)) {
      throw new Error(`Local draft model path cannot be a URL: ${opts.specDraftPath}`)
    }

    const stat = await fs.fileStat(opts.modelPath)
    if (!stat) {
      throw new Error(`Unable to stat model path: ${opts.modelPath}`)
    }
    const format = detectModelFormat(opts.modelPath)
    const capabilities = await this.detectCapabilities(
      opts.modelPath,
      !!opts.mmprojPath
    )

    const modelConfig: SplashModelConfig = {
      model_path: opts.modelPath,
      name: modelId,
      size_bytes: stat.size ?? opts.modelSize ?? 0,
      format: stat.isDirectory && format === 'unknown' ? 'mlx' : format,
      imported: true,
      ...(opts.mmprojPath ? { mmproj_path: opts.mmprojPath } : {}),
      ...(opts.specDraftPath ? { spec_draft_path: opts.specDraftPath } : {}),
      ...(capabilities.length > 0 ? { capabilities } : {}),
    }

    await fs.mkdir(modelDir)
    await fs.writeYaml(configPath, modelConfig)

    events.emit(AppEvent.onModelImported, {
      modelId,
      modelPath: opts.modelPath,
      size_bytes: modelConfig.size_bytes,
      capabilities,
    })
  }

  override async abortImport(modelId: string): Promise<void> {
    try {
      await this.downloads().cancelDownload(this.taskId(modelId))
    } catch (err) {
      logger.warn(`Failed to cancel Splash download for ${modelId}:`, err)
    }
    if (!isValidModelId(modelId)) return
    const modelDir = await joinPath([await this.modelsDir(), modelId])
    if (await fs.existsSync(modelDir)) {
      await fs.rm(modelDir).catch((err: unknown) => {
        logger.warn(`Failed to remove Splash temp folder for ${modelId}:`, err)
      })
    }
  }

  override async pauseImport(modelId: string): Promise<void> {
    await this.downloads().pauseDownload(this.taskId(modelId))
  }

  override async delete(modelId: string): Promise<void> {
    if (!isValidModelId(modelId)) {
      throw new Error(`Invalid modelId: ${modelId}`)
    }

    const modelDir = await joinPath([await this.modelsDir(), modelId])
    const configPath = await joinPath([modelDir, 'model.yml'])
    if (!(await fs.existsSync(configPath))) {
      const liveMatch = this.findCachedRemote(modelId)
      if (this.sessions.delete(modelId) || liveMatch) {
        if (liveMatch) this.remoteCache.delete(liveMatch.id)
        throw new Error(
          `Model ${modelId} is served externally by Splash and has no local Jan files to delete. Stop it in your Splash server instead.`
        )
      }
      throw new Error(`Model ${modelId} does not exist`)
    }

    const cfg = await fs.readYaml<SplashModelConfig>(configPath)
    if (cfg?.model_path && isManagedSubpath(cfg.model_path, modelId)) {
      const absModelPath = await this.resolveModelPath(cfg.model_path)
      const parent = dirOf(absModelPath)
      if (parent !== modelDir && (await fs.existsSync(parent))) {
        await fs.rm(parent)
      }
    }

    await fs.rm(modelDir)
    this.sessions.delete(modelId)
  }

  override async update(
    modelId: string,
    model: Partial<modelInfo>
  ): Promise<void> {
    if (!isValidModelId(modelId)) {
      throw new Error(`Invalid modelId: ${modelId}`)
    }

    const oldDir = await joinPath([await this.modelsDir(), modelId])
    const oldConfigPath = await joinPath([oldDir, 'model.yml'])
    if (!(await fs.existsSync(oldConfigPath))) {
      throw new Error(`Model ${modelId} does not exist`)
    }

    const cfg = await fs.readYaml<SplashModelConfig>(oldConfigPath)
    const nextId =
      typeof model.id === 'string' && model.id.length > 0 ? model.id : modelId
    const nextCfg: SplashModelConfig = {
      ...cfg,
      ...(typeof model.name === 'string' && model.name.trim()
        ? { name: model.name }
        : {}),
      ...(typeof model.embedding === 'boolean'
        ? { embedding: model.embedding }
        : {}),
      ...(Array.isArray(model.capabilities)
        ? { capabilities: model.capabilities }
        : {}),
    }

    if (nextId === modelId) {
      await fs.writeYaml(oldConfigPath, nextCfg)
      return
    }

    if (!isValidModelId(nextId)) {
      throw new Error(
        `Invalid modelId: ${nextId}. Only alphanumeric and / _ - . characters are allowed.`
      )
    }

    const newDir = await joinPath([await this.modelsDir(), nextId])
    if (await fs.existsSync(newDir)) {
      throw new Error(`Model with ID ${nextId} already exists`)
    }

    const rewrite = (p?: string) =>
      p && isManagedSubpath(p, modelId)
        ? `${SPLASH_MODELS_PREFIX}${nextId}/${p.slice(`${SPLASH_MODELS_PREFIX}${modelId}/`.length)}`
        : p

    const movedCfg: SplashModelConfig = {
      ...nextCfg,
      model_path: rewrite(nextCfg.model_path) ?? nextCfg.model_path,
      ...(nextCfg.mmproj_path ? { mmproj_path: rewrite(nextCfg.mmproj_path) } : {}),
      ...(nextCfg.spec_draft_path
        ? { spec_draft_path: rewrite(nextCfg.spec_draft_path) }
        : {}),
    }

    await fs.mv(oldDir, newDir)
    await fs.writeYaml(await joinPath([newDir, 'model.yml']), movedCfg)

    const active = this.sessions.get(modelId)
    if (active) {
      this.sessions.delete(modelId)
      const nextSessionModelId =
        active.session.model_id === modelId ? nextId : active.session.model_id
      this.sessions.set(nextId, {
        ...active,
        session: { ...active.session, model_id: nextSessionModelId },
      })
    }
  }

  private async detectCapabilities(
    modelPath: string,
    hasMmproj: boolean
  ): Promise<string[]> {
    const caps = new Set<string>(['tools'])
    if (hasMmproj) caps.add('vision')

    const stat = await fs.fileStat(modelPath).catch(() => null)
    const dir = stat?.isDirectory ? modelPath : dirOf(modelPath)
    const configPath = await joinPath([dir, 'config.json'])
    if (await fs.existsSync(configPath)) {
      try {
        const config = JSON.parse(await fs.readFileSync(configPath)) as {
          architectures?: string[]
          vision_config?: unknown
          visual_architectures?: unknown
        }
        const arch = config.architectures?.[0] ?? ''
        if (
          VISION_ARCH_RE.test(arch) ||
          config.vision_config ||
          config.visual_architectures
        ) {
          caps.add('vision')
        }
      } catch {
        // Ignore malformed config.json
      }
    }

    return Array.from(caps)
  }

  override async isToolSupported(modelId: string): Promise<boolean> {
    const live = this.findCachedRemote(modelId)
    if (live?.capabilities.includes('tools')) return true

    const cfg = await this.readModelConfig(modelId)
    if (!cfg) return false
    if (cfg.capabilities?.includes('tools')) return true

    const absPath = await this.resolveModelPath(cfg.model_path)
    const stat = await fs.fileStat(absPath).catch(() => null)
    const dir = stat?.isDirectory ? absPath : dirOf(absPath)

    for (const file of ['tokenizer_config.json', 'chat_template.jinja']) {
      const candidate = await joinPath([dir, file])
      if (!(await fs.existsSync(candidate))) continue
      try {
        const content = await fs.readFileSync(candidate)
        if (TOOL_TEMPLATE_RE.test(content)) return true
      } catch {
        // Ignore unreadable metadata
      }
    }

    return false
  }
}
