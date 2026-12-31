/**
 * Splash Extension - inference engine for Apple Silicon Macs.
 *
 * Splash (https://github.com/incoai/splash) is a local inference engine
 * built around a small set of model families, combining DFlash2 speculative
 * decoding with specialised Metal kernels. On the same GGUF it decodes
 * 2.5-5.4x faster than llama.cpp Metal on Apple Silicon (see
 * BENCHMARKS.md), which is why Jan on a Mac gets much faster with it.
 *
 * Integration mirrors the MLX extension: Jan-managed models live in
 * `splash/models/<id>/model.yml` next to their GGUF, so hub download,
 * import, delete, rename and per-model parameters behave the same way as
 * llama.cpp/MLX models. Splash itself serves an OpenAI-compatible API on
 * localhost (default http://127.0.0.1:8000/v1); Jan does not spawn it yet
 * (that needs a native plugin, like tauri-plugin-mlx), so `load` health
 * checks the running server and, for a Jan-downloaded model Splash is not
 * serving yet, fails with the exact `splash serve` command for that file.
 * Splash requires an Apple Silicon M3 or newer Mac on macOS 26.4+.
 */

import {
  AIEngine,
  getJanDataFolderPath,
  fs,
  joinPath,
  modelInfo,
  SessionInfo,
  UnloadResult,
  chatCompletion,
  chatCompletionChunk,
  ImportOptions,
  chatCompletionRequest,
  events,
  AppEvent,
  DownloadEvent,
  ServiceKeys,
  logger,
  type DownloadService,
  type InternalExtensionContext,
  type LoopbackFetch,
  type ServiceRegistry,
  type SettingComponentProps,
} from '@janhq/core'

import {
  DEFAULT_SPLASH_BASE_URL,
  isValidModelId,
  mergeModels,
  normalizeBaseUrl,
  parseModelsResponse,
  parseSseLine,
  portFromBaseUrl,
  splashServeCommand,
  splashUnavailableMessage,
} from './util'

const SETTINGS_KEY = '@janhq/splash-extension'

interface SplashModelConfig {
  model_path: string
  name?: string
  size_bytes?: number
  embedding?: boolean
  capabilities?: string[]
}

/**
 * Runs the engine on the extension host: registers it with the engine
 * manager, exactly like the MLX built-in.
 */
export async function activate(ctx: InternalExtensionContext): Promise<void> {
  const engine = new SplashExtension(
    ctx.internal.services,
    ctx.internal.loopbackFetch
  )
  ctx.subscriptions.add(ctx.internal.engines.register(engine))
  await engine.start().catch((error: unknown) =>
    ctx.log.error('Engine startup failed:', error)
  )
}

export default class SplashExtension extends AIEngine {
  readonly provider: string = 'splash'
  readonly providerId: string = 'splash'
  timeout: number = 600

  private config: Record<string, any> = {}
  private providerPath!: string

  constructor(
    private readonly services: Pick<ServiceRegistry, 'get'>,
    // Splash is on loopback; the host client bypasses every proxy.
    private readonly loopbackFetch: LoopbackFetch
  ) {
    super()
  }

  async start(): Promise<void> {
    const settings = structuredClone(SETTINGS)
    this.registerSettings(settings)
    for (const item of settings) {
      const defaultValue = item.controllerProps.value
      this.config[item.key] = await this.getSetting<typeof defaultValue>(
        item.key,
        defaultValue
      )
    }
    this.timeout = Number(this.config.timeout ?? 600) || 600
    logger.info('Splash provider registered, base URL', this.baseUrl())
  }

  // Settings persistence mirrors the MLX extension (webview storage).
  private registerSettings(settings: SettingComponentProps[]): void {
    settings.forEach((setting) => {
      setting.extensionName = SETTINGS_KEY
    })
    try {
      const saved = this.readSettings()
      settings.forEach((setting) => {
        const old = saved.find((e) => e.key === setting.key)
        if (old)
          setting.controllerProps.value =
            old.controllerProps?.value ?? setting.controllerProps.value
      })
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings))
    } catch (err) {
      logger.error(err)
    }
  }

  private readSettings(): SettingComponentProps[] {
    try {
      const parsed: unknown = JSON.parse(
        localStorage.getItem(SETTINGS_KEY) ?? '[]'
      )
      return Array.isArray(parsed) ? (parsed as SettingComponentProps[]) : []
    } catch (err) {
      logger.warn(err)
      return []
    }
  }

  override async getSettings(): Promise<SettingComponentProps[]> {
    return this.readSettings()
  }

  override async updateSettings(
    componentProps: Partial<SettingComponentProps>[]
  ): Promise<void> {
    const settings = this.readSettings()
    let updated = settings.map((setting) => {
      const patch = componentProps.find((p) => p.key === setting.key)
      if (patch?.controllerProps)
        setting.controllerProps.value = patch.controllerProps.value
      return setting
    })
    if (!updated.length) updated = componentProps as SettingComponentProps[]
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(updated))
    updated.forEach((setting) =>
      this.onSettingUpdate(setting.key, setting.controllerProps.value)
    )
  }

  onSettingUpdate<T>(key: string, value: T): void {
    this.config[key] = value
    if (key === 'timeout') this.timeout = Number(value) || 600
  }

  private baseUrl(): string {
    return normalizeBaseUrl(this.config.base_url ?? DEFAULT_SPLASH_BASE_URL)
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Origin: 'tauri://localhost',
    }
    const apiKey = String(this.config.api_key ?? '').trim()
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`
    return headers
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

  private async modelDir(modelId: string): Promise<string> {
    return joinPath([await this.getProviderPath(), 'models', modelId])
  }

  /** Jan-managed (downloaded/imported) models, like llama.cpp/MLX. */
  private async listManagedModels(): Promise<modelInfo[]> {
    const modelsDir = await joinPath([await this.getProviderPath(), 'models'])
    if (!(await fs.existsSync(modelsDir))) {
      await fs.mkdir(modelsDir)
      return []
    }
    const modelIds: string[] = []
    const stack = [modelsDir]
    while (stack.length > 0) {
      const currentDir = stack.pop() as string
      if (await fs.existsSync(await joinPath([currentDir, 'model.yml']))) {
        modelIds.push(currentDir.slice(modelsDir.length + 1))
        continue
      }
      for (const child of await fs.readdirSync(currentDir)) {
        if ((await fs.fileStat(child)).isDirectory) stack.push(child)
      }
    }
    const infos: modelInfo[] = []
    for (const modelId of modelIds) {
      const config = await fs.readYaml<SplashModelConfig>(
        await joinPath([modelsDir, modelId, 'model.yml'])
      )
      infos.push({
        id: modelId,
        name: config.name ?? modelId,
        providerId: this.provider,
        port: 0,
        sizeBytes: config.size_bytes ?? 0,
        embedding: config.embedding ?? false,
        capabilities: config.capabilities ?? ['tools', 'vision'],
      } as modelInfo)
    }
    return infos
  }

  /** Models the running Splash server reports. Never throws: a stopped
   * Splash server must not break listing for other providers. */
  private async fetchServerModels(): Promise<modelInfo[]> {
    try {
      const response = await this.loopbackFetch(`${this.baseUrl()}/models`, {
        method: 'GET',
        headers: this.headers(),
      })
      if (!response.ok) {
        logger.warn(`Splash /models returned ${response.status}`)
        return []
      }
      const body = await response.json().catch(() => null)
      return parseModelsResponse(body).map((model) => ({
        id: model.id,
        name: model.name,
        providerId: this.provider,
        port: portFromBaseUrl(this.baseUrl()),
        sizeBytes: 0,
        tags: ['splash', 'apple-silicon'],
        capabilities: ['tools', 'vision'],
      })) as modelInfo[]
    } catch (err) {
      logger.warn(splashUnavailableMessage(this.baseUrl()), err)
      return []
    }
  }

  override async list(): Promise<modelInfo[]> {
    const [managed, server] = await Promise.all([
      this.listManagedModels().catch((err) => {
        logger.warn('Failed to list Jan-managed Splash models', err)
        return [] as modelInfo[]
      }),
      this.fetchServerModels(),
    ])
    return mergeModels(managed, server)
  }

  override async get(modelId: string): Promise<modelInfo | undefined> {
    return (await this.list()).find((model) => model.id === modelId)
  }

  override async load(modelId: string): Promise<SessionInfo> {
    const serverModels = await this.fetchServerModels()
    if (serverModels.some((model) => model.id === modelId)) {
      return {
        pid: 0, // Jan does not own the Splash process yet.
        port: portFromBaseUrl(this.baseUrl()),
        model_id: modelId,
        model_path: '',
        is_embedding: false,
        api_key: String(this.config.api_key ?? ''),
      }
    }
    // Jan-downloaded model Splash is not serving: give the exact command
    // for the file Jan already downloaded, like MLX would load it.
    const configPath = await joinPath([
      await this.modelDir(modelId),
      'model.yml',
    ])
    if (await fs.existsSync(configPath)) {
      const config = await fs.readYaml<SplashModelConfig>(configPath)
      const modelPath = config.model_path.startsWith('/')
        ? config.model_path
        : await joinPath([await getJanDataFolderPath(), config.model_path])
      throw new Error(
        `Splash is not serving '${modelId}' yet. Start it with the model ` +
          `Jan downloaded, then reload in Jan:\n${splashServeCommand(modelId, modelPath)}`
      )
    }
    if (!serverModels.length)
      throw new Error(splashUnavailableMessage(this.baseUrl()))
    throw new Error(
      `Splash at ${this.baseUrl()} serves ` +
        `${serverModels.map((m) => m.id).join(', ')}, not '${modelId}'. ` +
        `Restart it with: splash serve --model ${modelId}`
    )
  }

  override async unload(_modelId: string): Promise<UnloadResult> {
    // Detaches Jan only; the user-run Splash server keeps running.
    return { success: true }
  }

  override async chat(
    opts: chatCompletionRequest,
    abortController?: AbortController
  ): Promise<chatCompletion | AsyncIterable<chatCompletionChunk>> {
    const url = `${this.baseUrl()}/chat/completions`
    const body = JSON.stringify(opts)
    if (opts.stream)
      return this.handleStreamingResponse(url, body, abortController)
    let response: Response
    try {
      response = await this.loopbackFetch(url, {
        method: 'POST',
        headers: this.headers(),
        body,
        signal: abortController?.signal,
      })
    } catch {
      throw new Error(splashUnavailableMessage(this.baseUrl()))
    }
    if (!response.ok) {
      const errData = await response.json().catch(() => null)
      throw new Error(
        `Splash API request failed (${response.status}): ${JSON.stringify(errData)}`
      )
    }
    return (await response.json()) as chatCompletion
  }

  private async *handleStreamingResponse(
    url: string,
    body: string,
    abortController?: AbortController
  ): AsyncIterable<chatCompletionChunk> {
    const combinedController = new AbortController()
    const timeoutId = setTimeout(
      () => combinedController.abort(new Error('Request timed out')),
      this.timeout * 1000
    )
    if (abortController?.signal) {
      if (abortController.signal.aborted) {
        combinedController.abort(abortController.signal.reason)
      } else {
        abortController.signal.addEventListener(
          'abort',
          () => combinedController.abort(abortController.signal.reason),
          { once: true }
        )
      }
    }
    let response: Response
    try {
      response = await this.loopbackFetch(url, {
        method: 'POST',
        headers: this.headers(),
        body,
        signal: combinedController.signal,
      })
    } catch {
      clearTimeout(timeoutId)
      throw new Error(splashUnavailableMessage(this.baseUrl()))
    }
    clearTimeout(timeoutId)
    if (!response.ok) {
      const errData = await response.json().catch(() => null)
      throw new Error(
        `Splash streaming request failed (${response.status}): ${JSON.stringify(errData)}`
      )
    }
    if (!response.body) throw new Error('Splash response body is null')
    const reader = response.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''
        for (const line of lines) {
          const chunk = parseSseLine(line)
          if (chunk) yield chunk as chatCompletionChunk
        }
      }
      const last = parseSseLine(buffer)
      if (last) yield last as chatCompletionChunk
    } finally {
      reader.releaseLock()
    }
  }

  // Download / import / delete / rename parity with llama.cpp and MLX:
  // same model.yml layout, same Downloads service, same events.

  private downloads(): DownloadService {
    const service = this.services.get(ServiceKeys.Downloads)
    if (!service) throw new Error('Downloads service is not available')
    return service
  }

  private createDownloadTaskId(modelId: string) {
    const cleanModelId = modelId.includes('.')
      ? modelId.slice(0, modelId.indexOf('.'))
      : modelId
    return `${this.provider}/${cleanModelId}`
  }

  override async import(modelId: string, opts: ImportOptions): Promise<void> {
    if (!isValidModelId(modelId))
      throw new Error(
        `Invalid modelId: ${modelId}. Only alphanumeric and / _ - . characters are allowed.`
      )
    const modelDir = await this.modelDir(modelId)
    const configPath = await joinPath([modelDir, 'model.yml'])
    if (await fs.existsSync(configPath))
      throw new Error(`Model ${modelId} already exists`)

    const sourcePath = opts.modelPath
    let modelConfig: SplashModelConfig
    if (sourcePath.startsWith('https://')) {
      // Hub download: GGUF (plus any extra files) into splash/models/<id>/.
      const filename =
        sourcePath.split('/').pop()?.split('?')[0] || 'model.gguf'
      const localPath = await joinPath([modelDir, filename])
      const downloadItems: any[] = [
        { url: sourcePath, save_path: localPath, model_id: modelId },
        ...(opts.files ?? []).map(async (file) => ({
          url: file.url,
          save_path: await joinPath([modelDir, file.filename]),
          model_id: modelId,
        })),
      ]
      const items = await Promise.all(downloadItems)
      try {
        await this.downloads().downloadFiles(
          items,
          this.createDownloadTaskId(modelId),
          (transferred: number, total: number) => {
            events.emit(DownloadEvent.onFileDownloadUpdate, {
              modelId,
              percent: transferred / total,
              size: { transferred, total },
              downloadType: 'Model',
            })
          }
        )
      } catch (error) {
        const errorMessage =
          error instanceof Error ? error.message : String(error)
        if (
          errorMessage.includes('cancelled') ||
          errorMessage.includes('aborted')
        ) {
          events.emit(DownloadEvent.onFileDownloadStopped, {
            modelId,
            downloadType: 'Model',
          })
          return
        }
        events.emit(DownloadEvent.onFileDownloadError, {
          modelId,
          downloadType: 'Model',
          error: errorMessage,
        })
        throw error
      }
      modelConfig = {
        model_path: `splash/models/${modelId}/${filename}`,
        name: modelId,
        size_bytes: opts.modelSize ?? 0,
        capabilities: ['tools', 'vision'],
      }
      await fs.mkdir(modelDir)
      await fs.writeYaml(configPath, modelConfig)
      events.emit(DownloadEvent.onFileDownloadAndVerificationSuccess, {
        modelId,
        downloadType: 'Model',
      })
    } else {
      // Local GGUF file or model folder: register in place, no copy.
      if (!(await fs.existsSync(sourcePath)))
        throw new Error(`Model not found: ${sourcePath}`)
      const stat = await fs.fileStat(sourcePath)
      modelConfig = {
        model_path: sourcePath,
        name: modelId,
        size_bytes: stat.size,
        capabilities: ['tools', 'vision'],
      }
      await fs.mkdir(modelDir)
      await fs.writeYaml(configPath, modelConfig)
    }
    events.emit(AppEvent.onModelImported, {
      modelId,
      modelPath: modelConfig.model_path,
      size_bytes: modelConfig.size_bytes,
      capabilities: modelConfig.capabilities,
    })
  }

  override async abortImport(modelId: string): Promise<void> {
    try {
      await this.downloads().cancelDownload(
        this.createDownloadTaskId(modelId)
      )
    } catch (cancelError) {
      logger.warn('Failed to cancel download task:', cancelError)
    }
    const modelDir = await this.modelDir(modelId)
    if (await fs.existsSync(modelDir)) await fs.rm(modelDir)
  }

  override async pauseImport(modelId: string): Promise<void> {
    await this.downloads().pauseDownload(this.createDownloadTaskId(modelId))
  }

  override async delete(modelId: string): Promise<void> {
    const modelDir = await this.modelDir(modelId)
    const configPath = await joinPath([modelDir, 'model.yml'])
    if (!(await fs.existsSync(configPath))) {
      throw new Error(
        `Model ${modelId} is not managed by Jan. Remove it from your Splash installation instead.`
      )
    }
    // Deleting the folder removes model.yml and any Jan-downloaded GGUF
    // inside it; a local file registered in place is left untouched.
    await fs.rm(modelDir)
  }

  override async update(
    modelId: string,
    model: Partial<modelInfo>
  ): Promise<void> {
    if (!model.id || model.id === modelId) return
    const modelDir = await this.modelDir(modelId)
    const config = await fs.readYaml<SplashModelConfig>(
      await joinPath([modelDir, 'model.yml'])
    )
    const newDir = await this.modelDir(model.id)
    if (await fs.existsSync(newDir))
      throw new Error(`Model with ID ${model.id} already exists`)
    await fs.mv(modelDir, newDir)
    await fs.writeYaml(await joinPath([newDir, 'model.yml']), {
      ...config,
      name: model.name ?? config.name,
      model_path: config.model_path.replace(
        `splash/models/${modelId}`,
        `splash/models/${model.id}`
      ),
    })
  }

  override async getLoadedModels(): Promise<string[]> {
    return (await this.fetchServerModels()).map((model) => model.id)
  }

  async getModelProps(
    modelId: string
  ): Promise<{ nCtx: number; modelAlias?: string }> {
    // Splash sizes context automatically (up to the model native window);
    // report the per-model ctx_len parameter when the user set one.
    return { nCtx: this.config.ctx_size ?? 32768, modelAlias: modelId }
  }

  override async isToolSupported(_modelId: string): Promise<boolean> {
    return true
  }
}
