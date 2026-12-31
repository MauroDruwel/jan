import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react'
import '@testing-library/jest-dom'

const hoisted = vi.hoisted(() => ({
  importMock: vi.fn().mockResolvedValue(undefined),
  addLocal: vi.fn(),
  removeLocal: vi.fn(),
  navigate: vi.fn(),
  fetchRepo: vi.fn(),
  downloads: {} as Record<string, { name: string; progress: number }>,
  localDownloadingModels: new Set<string>(),
  splashModels: [] as Array<{ id: string }>,
  listeners: new Map<string, (state: { modelId: string }) => void>(),
}))

vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))
vi.mock('@/hooks/useDownloadStore', () => ({
  useDownloadStore: () => ({
    downloads: hoisted.downloads,
    localDownloadingModels: hoisted.localDownloadingModels,
    addLocalDownloadingModel: hoisted.addLocal,
    removeLocalDownloadingModel: hoisted.removeLocal,
  }),
}))
vi.mock('@/hooks/useGeneralSetting', () => ({
  useGeneralSetting: (sel: (s: { huggingfaceToken: string }) => string) =>
    sel({ huggingfaceToken: '' }),
}))
vi.mock('@/hooks/useModelProvider', () => ({
  useModelProvider: (
    sel: (s: {
      getProviderByName: (name: string) => { models: Array<{ id: string }> }
    }) => unknown
  ) =>
    sel({
      getProviderByName: () => ({ models: hoisted.splashModels }),
    }),
}))
vi.mock('@/hooks/useServiceHub', () => ({
  useServiceHub: () => ({ models: () => ({ fetchHuggingFaceRepo: hoisted.fetchRepo }) }),
}))
vi.mock('@/i18n', () => ({ useTranslation: () => ({ t: (k: string) => k }) }))
vi.mock('@tanstack/react-router', () => ({ useNavigate: () => hoisted.navigate }))
vi.mock('@janhq/core', () => ({
  DownloadEvent: { onFileDownloadAndVerificationSuccess: 'fdvs' },
  EngineManager: { instance: () => ({ get: () => ({ import: hoisted.importMock }) }) },
  events: {
    on: (name: string, fn: (state: { modelId: string }) => void) =>
      hoisted.listeners.set(name, fn),
    off: (name: string) => hoisted.listeners.delete(name),
  },
}))

import { SplashModelDownloadAction } from '../SplashModelDownloadAction'

const model: any = {
  model_name: 'Qwen4-35B-A3B-GGUF',
  developer: 'unsloth',
  is_mlx: false,
  mmproj_models: [],
  specQuants: [],
}

const variant = {
  model_id: 'qwen4-q4',
  path: 'https://huggingface.co/unsloth/Qwen4/resolve/main/model.gguf',
}

describe('SplashModelDownloadAction', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    hoisted.importMock.mockResolvedValue(undefined)
    hoisted.downloads = {}
    hoisted.localDownloadingModels = new Set<string>()
    hoisted.splashModels = []
    hoisted.listeners.clear()
  })

  it('downloads the selected GGUF variant through the Splash engine', async () => {
    render(<SplashModelDownloadAction model={model} variant={variant} />)
    fireEvent.click(screen.getByText('Splash'))
    await waitFor(() =>
      expect(hoisted.importMock).toHaveBeenCalledWith('qwen4-q4', {
        modelPath: 'https://huggingface.co/unsloth/Qwen4/resolve/main/model.gguf',
        mmprojPath: undefined,
        specDraftPath: undefined,
        specDraftKind: undefined,
      })
    )
    // Namespaced key: a llama.cpp download of the same quant id must not
    // share download state with Splash.
    expect(hoisted.addLocal).toHaveBeenCalledWith('splash/qwen4-q4')
    // The local flag is cleared when the import settles, not left behind.
    await waitFor(() =>
      expect(hoisted.removeLocal).toHaveBeenCalledWith('splash/qwen4-q4')
    )
  })

  it('passes mmproj and spec-draft sidecars like the llama.cpp action', async () => {
    const withSidecars: any = {
      ...model,
      mmproj_models: [
        { model_id: 'mmproj-f16', path: 'https://huggingface.co/unsloth/Qwen4/resolve/main/mmproj-f16.gguf' },
      ],
      specQuants: [
        {
          model_id: 'mtp-qwen4-q4',
          path: 'https://huggingface.co/unsloth/Qwen4/resolve/main/mtp-qwen4-q4.gguf',
        },
      ],
    }
    render(<SplashModelDownloadAction model={withSidecars} variant={variant} />)
    fireEvent.click(screen.getByText('Splash'))
    await waitFor(() =>
      expect(hoisted.importMock).toHaveBeenCalledWith('qwen4-q4', {
        modelPath: variant.path,
        mmprojPath: 'https://huggingface.co/unsloth/Qwen4/resolve/main/mmproj-f16.gguf',
        specDraftPath: 'https://huggingface.co/unsloth/Qwen4/resolve/main/mtp-qwen4-q4.gguf',
        specDraftKind: 'mtp',
      })
    )
  })

  it('renders nothing for a GGUF model without a variant', () => {
    const { container } = render(<SplashModelDownloadAction model={model} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('downloads MLX repo files even when a quant variant is passed', async () => {
    hoisted.fetchRepo.mockResolvedValue({
      siblings: [
        { rfilename: 'model.safetensors' },
        { rfilename: 'config.json' },
        { rfilename: 'tokenizer.json' },
      ],
    })
    const mlxModel: any = {
      model_name: 'Qwen4-35B-A3B-4bit',
      developer: 'mlx-community',
      is_mlx: true,
      quants: [variant],
    }
    render(<SplashModelDownloadAction model={mlxModel} variant={variant} />)
    fireEvent.click(screen.getByText('Splash'))
    await waitFor(() =>
      expect(hoisted.importMock).toHaveBeenCalledWith('Qwen4-35B-A3B-4bit', {
        modelPath:
          'https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/resolve/main/model.safetensors',
        files: [
          {
            url: 'https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/resolve/main/config.json',
            filename: 'config.json',
          },
          {
            url: 'https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/resolve/main/tokenizer.json',
            filename: 'tokenizer.json',
          },
        ],
      })
    )
    expect(hoisted.addLocal).toHaveBeenCalledWith('splash/Qwen4-35B-A3B-4bit')
  })

  it('shows progress only for the namespaced Splash download', () => {
    // A llama.cpp download of the same quant id (bare key) is not ours.
    hoisted.downloads = { 'qwen4-q4': { name: 'qwen4-q4', progress: 0.5 } }
    const { rerender } = render(
      <SplashModelDownloadAction model={model} variant={variant} />
    )
    expect(screen.getByText('Splash')).toBeInTheDocument()

    hoisted.downloads = {
      'splash/qwen4-q4': { name: 'splash/qwen4-q4', progress: 0.5 },
    }
    rerender(<SplashModelDownloadAction key="b" model={model} variant={variant} />)
    expect(screen.getByText('50%')).toBeInTheDocument()
  })

  it('marks downloaded only on the Splash-namespaced success event', () => {
    render(<SplashModelDownloadAction model={model} variant={variant} />)
    const onSuccess = hoisted.listeners.get('fdvs')
    expect(onSuccess).toBeDefined()
    // llama.cpp finishing the same quant must not flip Splash to downloaded.
    act(() => onSuccess?.({ modelId: 'qwen4-q4' }))
    expect(screen.getByText('Splash')).toBeInTheDocument()
    act(() => onSuccess?.({ modelId: 'splash/qwen4-q4' }))
    expect(screen.getByText(/hub:newChat/)).toBeInTheDocument()
  })

  it('shows New Chat when the Splash provider already has the model', () => {
    hoisted.splashModels = [{ id: 'qwen4-q4' }]
    render(<SplashModelDownloadAction model={model} variant={variant} />)
    fireEvent.click(screen.getByText(/hub:newChat/))
    expect(hoisted.navigate).toHaveBeenCalledWith(
      expect.objectContaining({
        search: { threadModel: { id: 'qwen4-q4', provider: 'splash' } },
      })
    )
  })

  it('clears the local flag when the import fails', async () => {
    hoisted.importMock.mockRejectedValue(new Error('boom'))
    render(<SplashModelDownloadAction model={model} variant={variant} />)
    fireEvent.click(screen.getByText('Splash'))
    await waitFor(() =>
      expect(hoisted.removeLocal).toHaveBeenCalledWith('splash/qwen4-q4')
    )
  })
})
