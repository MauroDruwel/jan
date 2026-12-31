import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppEvent, DownloadEvent, ServiceKeys, events, fs } from '@janhq/core'
import SplashExtension, { activate } from './index'

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) {
        controller.enqueue(encoder.encode(frame))
      }
      controller.close()
    },
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  })
}

describe('SplashExtension', () => {
  const downloadFiles = vi.fn(async () => undefined)
  const cancelDownload = vi.fn(async () => undefined)
  const pauseDownload = vi.fn(async () => undefined)
  const loopbackFetch = vi.fn<typeof fetch>()

  const services = {
    get: vi.fn((key: { id: string }) =>
      key.id === ServiceKeys.Downloads.id
        ? { downloadFiles, cancelDownload, pauseDownload }
        : undefined
    ),
  }

  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    vi.mocked(fs.existsSync).mockResolvedValue(false)
    vi.mocked(fs.readdirSync).mockResolvedValue([])
    vi.mocked(fs.fileStat).mockResolvedValue({ isDirectory: false, size: 1234 } as never)
  })

  it('registers engine, provides ServiceKeys.Splash, and syncs api_key changes', async () => {
    const register = vi.fn(() => ({ dispose: vi.fn() }))
    let capturedService: { getEndpoint: () => { baseUrl: string; apiKey: string } } | undefined
    const provide = vi.fn((_key: unknown, svc: typeof capturedService) => {
      capturedService = svc
      return { dispose: vi.fn() }
    })
    let onSettingChange: ((change: { key: string; value: unknown }) => void) | undefined
    const secretSettings = {
      get: vi.fn(async () => undefined),
      set: vi.fn(async () => undefined),
      onDidChange: vi.fn((listener: typeof onSettingChange) => {
        onSettingChange = listener
        return { dispose: vi.fn() }
      }),
    }
    const ctx = {
      settings: secretSettings,
      internal: { services: { get: services.get, provide }, engines: { register }, loopbackFetch },
      subscriptions: { add: vi.fn() },
      log: { error: vi.fn(), info: vi.fn(), warn: vi.fn(), debug: vi.fn() },
    } as never

    await activate(ctx)

    expect(register).toHaveBeenCalledTimes(1)
    expect(provide).toHaveBeenCalledWith(ServiceKeys.Splash, expect.any(Object))
    expect(capturedService?.getEndpoint().apiKey).toBe('')
    onSettingChange?.({ key: 'api_key', value: ' live-tok ' })
    expect(capturedService?.getEndpoint().apiKey).toBe('live-tok')
  })

  it('stores api_key in secret settings, never exposes it in getSettings, and preserves legacy key if keyring fails', async () => {
    const secrets = new Map<string, string>()
    const secretSettings = {
      get: vi.fn(async <T extends string>(key: string) => secrets.get(key) as T | undefined),
      set: vi.fn(async (key: string, value: string) => {
        secrets.set(key, value)
      }),
    }

    // Seed legacy plaintext entry and verify start() migrates & scrubs it.
    localStorage.setItem(
      '@janhq/splash-extension',
      JSON.stringify([
        { key: 'base_url', controllerProps: { value: 'http://127.0.0.1:8000/v1' } },
        { key: 'api_key', controllerProps: { value: 'legacy-secret' } },
      ])
    )

    const engine = new SplashExtension(services, loopbackFetch, secretSettings)
    await engine.start()

    expect(secrets.get('api_key')).toBe('legacy-secret')
    expect(localStorage.getItem('@janhq/splash-extension')).not.toContain('legacy-secret')
    expect(engine.getEndpoint().apiKey).toBe('legacy-secret')

    await engine.updateSettings([
      { key: 'base_url', controllerProps: { value: 'http://127.0.0.1:9123' } },
      { key: 'api_key', controllerProps: { value: 'secret-key' } },
      { key: 'ctx_len', controllerProps: { value: 65536 } },
    ])

    expect(secrets.get('api_key')).toBe('secret-key')
    expect(localStorage.getItem('@janhq/splash-extension')).not.toContain('secret-key')
    expect(engine.getEndpoint()).toEqual({
      baseUrl: 'http://127.0.0.1:9123/v1',
      apiKey: 'secret-key',
    })
    const loadedSettings = await engine.getSettings()
    expect(loadedSettings.find((s) => s.key === 'api_key')).toBeUndefined()

    // If keyring write throws during migration, localStorage keeps the legacy key.
    localStorage.setItem(
      '@janhq/splash-extension',
      JSON.stringify([
        { key: 'base_url', controllerProps: { value: 'http://127.0.0.1:8000/v1' } },
        { key: 'api_key', controllerProps: { value: 'unsaved-legacy' } },
      ])
    )
    const failingSecrets = {
      get: vi.fn(async () => undefined),
      set: vi.fn(async () => {
        throw new Error('keyring locked')
      }),
    }
    const retryEngine = new SplashExtension(services, loopbackFetch, failingSecrets)
    await retryEngine.start()
    expect(retryEngine.getEndpoint().apiKey).toBe('unsaved-legacy')
    expect(localStorage.getItem('@janhq/splash-extension')).toContain('unsaved-legacy')
    expect((await retryEngine.getSettings()).find((s) => s.key === 'api_key')).toBeUndefined()
  })

  it('lists and merges managed models with live /v1/models', async () => {
    vi.mocked(fs.existsSync).mockImplementation(async (p) =>
      p === '/jan/splash/models' || p === '/jan/splash/models/qwen/model.yml'
    )
    vi.mocked(fs.readdirSync).mockResolvedValue(['/jan/splash/models/qwen'])
    vi.mocked(fs.fileStat).mockResolvedValue({ isDirectory: true, size: 42 } as never)
    vi.mocked(fs.readYaml).mockResolvedValue({
      model_path: 'splash/models/qwen/model.gguf',
      name: 'Qwen Managed',
      size_bytes: 999,
      capabilities: ['tools'],
    })
    loopbackFetch.mockResolvedValueOnce(
      jsonResponse({
        data: [
          { id: 'qwen', context_length: 65536, input_modalities: ['text', 'image'] },
          { id: 'live-only', input_modalities: ['text'] },
        ],
      })
    )

    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()
    const models = await engine.list()

    expect(models).toEqual([
      expect.objectContaining({
        id: 'qwen',
        name: 'Qwen Managed',
        sizeBytes: 999,
        capabilities: ['tools', 'vision'],
      }),
      expect.objectContaining({
        id: 'live-only',
        name: 'live-only',
        capabilities: ['tools'],
      }),
    ])
  })

  it('handles load success, auto_unload, model mismatch, and engine_exit_overdue', async () => {
    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()

    loopbackFetch.mockResolvedValueOnce(
      jsonResponse({ data: [{ id: 'model-a', context_length: 16384 }] })
    )
    const session = await engine.load('model-a')
    expect(session.model_id).toBe('model-a')
    expect(await engine.getLoadedModels()).toEqual(['model-a'])
    expect(await engine.getModelProps('model-a')).toEqual({
      nCtx: 16384,
      modelAlias: 'model-a',
    })

    // Mismatch error names served model and switch command.
    loopbackFetch.mockResolvedValueOnce(
      jsonResponse({ data: [{ id: 'model-a' }] })
    )
    await expect(engine.load('model-b')).rejects.toThrow(/serving \[model-a\]/)

    // Unreachable + 503 engine_exit_overdue surfaces actionable status.
    loopbackFetch
      .mockRejectedValueOnce(new Error('ECONNREFUSED'))
      .mockResolvedValueOnce(jsonResponse({ status: 'engine_exit_overdue' }, 503))
    await expect(engine.load('model-c')).rejects.toThrow(/still exiting/i)

    // Loading a new model with auto_unload=true detaches the old session.
    loopbackFetch.mockResolvedValueOnce(
      jsonResponse({ data: [{ id: 'model-d' }] })
    )
    await engine.load('model-d')
    expect(await engine.getLoadedModels()).toEqual(['model-d'])

    expect(await engine.unload('model-d')).toEqual({ success: true })
    expect(await engine.unload('model-d')).toMatchObject({ success: false })

    // Empty /v1/models must fail instead of creating a phantom session.
    loopbackFetch.mockResolvedValueOnce(jsonResponse({ data: [] }))
    await expect(engine.load('model-empty')).rejects.toThrow(/returned no models/i)

    // Matches the `local/<modelId>` serve contract and sends served ID on chat.
    loopbackFetch.mockResolvedValueOnce(
      jsonResponse({ data: [{ id: 'local/qwen-35b', context_length: 8192 }] })
    )
    const localSession = await engine.load('qwen-35b')
    expect(localSession.model_id).toBe('local/qwen-35b')
    loopbackFetch.mockResolvedValueOnce(jsonResponse({ id: '1', choices: [] }))
    await engine.chat({
      model: 'qwen-35b',
      stream: false,
      messages: [{ role: 'user', content: 'hi' }],
    })
    const [, chatInit] = loopbackFetch.mock.calls.at(-1)!
    expect(JSON.parse(String(chatInit?.body)).model).toBe('local/qwen-35b')
  })

  it('rejects non-https sidecars, filename traversal, and missing fileStat', async () => {
    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()

    await expect(
      engine.import('bad-mmproj', {
        modelPath: 'https://huggingface.co/org/repo/resolve/main/model.gguf',
        mmprojPath: 'http://insecure.example/mmproj.gguf',
      })
    ).rejects.toThrow(/https:\/\//i)

    await expect(
      engine.import('bad-sidecar', {
        modelPath: 'https://huggingface.co/org/repo/resolve/main/model.gguf',
        files: [
          {
            url: 'https://huggingface.co/org/repo/resolve/main/config.json',
            filename: '../escape.json',
          },
        ],
      })
    ).rejects.toThrow(/unsafe sidecar filename/i)

    vi.mocked(fs.existsSync).mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    vi.mocked(fs.fileStat).mockResolvedValueOnce(undefined as never)
    await expect(
      engine.import('unstatable', { modelPath: '/Users/me/model.gguf' })
    ).rejects.toThrow(/unable to stat/i)
  })

  it('handles delete on live-only models honestly without claiming disk removal', async () => {
    loopbackFetch.mockResolvedValueOnce(
      jsonResponse({ data: [{ id: 'live-only' }] })
    )
    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()
    await engine.load('live-only')

    await expect(engine.delete('live-only')).rejects.toThrow(/served externally/i)
    expect(await engine.getLoadedModels()).toEqual([])
    expect(fs.rm).not.toHaveBeenCalled()
  })

  it('streams SSE tool-call deltas across CRLF chunks and flushes trailing line', async () => {
    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()
    await engine.updateSettings([
      { key: 'api_key', controllerProps: { value: 'tok' } },
    ])

    loopbackFetch.mockResolvedValueOnce(
      sseResponse([
        ': keep-alive\r\n\r\n',
        'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"ping","arguments":""}}]}}]}\r\n',
        'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"x\\":1}"}}]}}]}\r\n',
        'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
      ])
    )

    const iterable = (await engine.chat({
      model: 'm',
      stream: true,
      messages: [{ role: 'user', content: 'hi' }],
      repeat_penalty: 1.2,
    })) as AsyncIterable<{ choices: Array<{ finish_reason?: string | null }> }>

    const chunks = []
    for await (const c of iterable) chunks.push(c)

    expect(chunks).toHaveLength(3)
    expect(chunks[2].choices[0].finish_reason).toBe('tool_calls')
    const [url, init] = loopbackFetch.mock.calls[0]
    expect(url).toBe('http://127.0.0.1:8000/v1/chat/completions')
    expect((init?.headers as Record<string, string>).Authorization).toBe('Bearer tok')
    const sent = JSON.parse(String(init?.body))
    expect(sent.repetition_penalty).toBe(1.2)
    expect('repeat_penalty' in sent).toBe(false)
  })

  it('imports GGUF via HTTPS, emits completion events, and supports abort/pause', async () => {
    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()

    await engine.import('qwen-gguf', {
      modelPath: 'https://huggingface.co/unsloth/Qwen/resolve/main/model.gguf',
      modelSize: 500,
    })

    expect(downloadFiles).toHaveBeenCalledTimes(1)
    expect(fs.writeYaml).toHaveBeenCalledWith(
      '/jan/splash/models/qwen-gguf/model.yml',
      expect.objectContaining({
        model_path: 'splash/models/qwen-gguf/model.gguf',
        format: 'gguf',
        imported: false,
      })
    )
    expect(events.emit).toHaveBeenCalledWith(
      AppEvent.onModelImported,
      expect.objectContaining({ modelId: 'qwen-gguf' })
    )
    // Download events carry the provider-namespaced id so they cannot
    // collide with a llama.cpp download of the same quant id.
    expect(events.emit).toHaveBeenCalledWith(
      DownloadEvent.onFileDownloadAndVerificationSuccess,
      expect.objectContaining({ modelId: 'splash/qwen-gguf' })
    )

    await engine.pauseImport('qwen-gguf')
    expect(pauseDownload).toHaveBeenCalledWith('splash/qwen-gguf')
    await engine.abortImport('qwen-gguf')
    expect(cancelDownload).toHaveBeenCalledWith('splash/qwen-gguf')
  })

  it('imports local folder without copying and never deletes external weights', async () => {
    let imported = false
    vi.mocked(fs.existsSync).mockImplementation(async (p) =>
      p === '/Users/me/qwen-mlx' ||
      p === '/Users/me/qwen-mlx/config.json' ||
      (imported && p === '/jan/splash/models/qwen-mlx/model.yml')
    )
    vi.mocked(fs.fileStat).mockResolvedValue({ isDirectory: true, size: 777 } as never)
    vi.mocked(fs.readFileSync).mockResolvedValue(
      JSON.stringify({ architectures: ['Qwen3VLForConditionalGeneration'] })
    )

    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()
    await engine.import('qwen-mlx', { modelPath: '/Users/me/qwen-mlx' })
    imported = true

    expect(fs.writeYaml).toHaveBeenCalledWith(
      '/jan/splash/models/qwen-mlx/model.yml',
      expect.objectContaining({
        model_path: '/Users/me/qwen-mlx',
        imported: true,
        capabilities: expect.arrayContaining(['tools', 'vision']),
      })
    )

    vi.mocked(fs.readYaml).mockResolvedValue({
      model_path: '/Users/me/qwen-mlx',
      imported: true,
    })
    await engine.delete('qwen-mlx')
    expect(fs.rm).toHaveBeenCalledTimes(1)
    expect(fs.rm).toHaveBeenCalledWith('/jan/splash/models/qwen-mlx')
  })

  it('renames both display name and model id while rewriting managed paths', async () => {
    vi.mocked(fs.existsSync).mockImplementation(async (p) =>
      p === '/jan/splash/models/old-id/model.yml'
    )
    vi.mocked(fs.readYaml).mockResolvedValue({
      model_path: 'splash/models/old-id/model.gguf',
      mmproj_path: 'splash/models/old-id/mmproj.gguf',
      name: 'Old Name',
    })

    const engine = new SplashExtension(services, loopbackFetch)
    await engine.start()

    // Display name update stays in place.
    await engine.update('old-id', { name: 'New Display' })
    expect(fs.mv).not.toHaveBeenCalled()
    expect(fs.writeYaml).toHaveBeenCalledWith(
      '/jan/splash/models/old-id/model.yml',
      expect.objectContaining({ name: 'New Display' })
    )

    // ID rename moves directory and rewrites managed relative paths.
    await engine.update('old-id', { id: 'new-id', name: 'New Name' })
    expect(fs.mv).toHaveBeenCalledWith(
      '/jan/splash/models/old-id',
      '/jan/splash/models/new-id'
    )
    expect(fs.writeYaml).toHaveBeenCalledWith(
      '/jan/splash/models/new-id/model.yml',
      expect.objectContaining({
        model_path: 'splash/models/new-id/model.gguf',
        mmproj_path: 'splash/models/new-id/mmproj.gguf',
        name: 'New Name',
      })
    )
  })
})
