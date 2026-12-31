import { vi } from 'vitest'

;(globalThis as Record<string, unknown>).SETTINGS = [
  {
    key: 'base_url',
    title: 'Splash Base URL',
    description: 'OpenAI-compatible endpoint of your local Splash server.',
    controllerType: 'input',
    controllerProps: { value: 'http://127.0.0.1:8000/v1' },
  },
  {
    key: 'api_key',
    title: 'API Key (optional)',
    description: 'Optional API key.',
    controllerType: 'input',
    controllerProps: { value: '' },
  },
  {
    key: 'ctx_len',
    title: 'Default Context Size',
    description: 'Fallback context size.',
    controllerType: 'input',
    controllerProps: { value: 32768 },
  },
  {
    key: 'timeout',
    title: 'Request Timeout (seconds)',
    description: 'Idle timeout.',
    controllerType: 'input',
    controllerProps: { value: 600 },
  },
  {
    key: 'auto_unload',
    title: 'Auto detach previous model',
    description: 'Detach previous model on load.',
    controllerType: 'checkbox',
    controllerProps: { value: true },
  },
]

const stored = new Map<string, string>()
const localStorageMock = {
  getItem: vi.fn((key: string) => stored.get(key) ?? null),
  setItem: vi.fn((key: string, value: string) => void stored.set(key, value)),
  removeItem: vi.fn((key: string) => void stored.delete(key)),
  clear: vi.fn(() => stored.clear()),
}

Object.defineProperty(globalThis, 'localStorage', {
  value: localStorageMock,
  writable: true,
})

const joinPath = vi.fn((parts: string[]) => parts.join('/'))

class AIEngineMock {
  async getSetting<T>(key: string, def: T): Promise<T> {
    const settings = (await (this as unknown as { getSettings: () => Promise<Array<{ key: string; controllerProps: { value: unknown } }>> }).getSettings()) ?? []
    const found = settings.find((s) => s.key === key)
    return (found?.controllerProps?.value as T) ?? def
  }
}

vi.mock('@janhq/core', () => ({
  ServiceKeys: { Downloads: { id: 'downloads' }, Splash: { id: 'splash' } },
  logger: {
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  },
  getJanDataFolderPath: vi.fn(async () => '/jan'),
  fs: {
    existsSync: vi.fn(async () => false),
    readdirSync: vi.fn(async () => []),
    fileStat: vi.fn(async () => ({ isDirectory: false, size: 0 })),
    mkdir: vi.fn(async () => undefined),
    rm: vi.fn(async () => undefined),
    mv: vi.fn(async () => undefined),
    readYaml: vi.fn(async () => ({})),
    writeYaml: vi.fn(async () => undefined),
    readFileSync: vi.fn(async () => ''),
  },
  joinPath,
  events: {
    emit: vi.fn(),
  },
  AppEvent: {
    onModelImported: 'onModelImported',
  },
  DownloadEvent: {
    onFileDownloadUpdate: 'onFileDownloadUpdate',
    onFileDownloadStopped: 'onFileDownloadStopped',
    onFileDownloadError: 'onFileDownloadError',
    onFileDownloadAndVerificationSuccess: 'onFileDownloadAndVerificationSuccess',
  },
  AIEngine: AIEngineMock,
}))
