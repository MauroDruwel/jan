import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import '@testing-library/jest-dom'

const hoisted = vi.hoisted(() => ({
  importMock: vi.fn().mockResolvedValue(undefined),
  addLocal: vi.fn(),
  removeLocal: vi.fn(),
  navigate: vi.fn(),
}))

vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))
vi.mock('@/hooks/useDownloadStore', () => ({
  useDownloadStore: () => ({
    downloads: {},
    localDownloadingModels: new Set<string>(),
    addLocalDownloadingModel: hoisted.addLocal,
    removeLocalDownloadingModel: hoisted.removeLocal,
  }),
}))
vi.mock('@/hooks/useGeneralSetting', () => ({
  useGeneralSetting: (sel: (s: { huggingfaceToken: string }) => string) =>
    sel({ huggingfaceToken: '' }),
}))
vi.mock('@/hooks/useModelProvider', () => {
  const useModelProvider: any = () => ({})
  useModelProvider.getState = () => ({
    getProviderByName: () => ({ models: [] }),
  })
  return { useModelProvider }
})
vi.mock('@/hooks/useServiceHub', () => ({
  useServiceHub: () => ({ models: () => ({ fetchHuggingFaceRepo: vi.fn() }) }),
}))
vi.mock('@/i18n', () => ({ useTranslation: () => ({ t: (k: string) => k }) }))
vi.mock('@tanstack/react-router', () => ({ useNavigate: () => hoisted.navigate }))
vi.mock('@janhq/core', () => ({
  DownloadEvent: { onFileDownloadAndVerificationSuccess: 'fdvs' },
  EngineManager: { instance: () => ({ get: () => ({ import: hoisted.importMock }) }) },
  events: { on: vi.fn(), off: vi.fn() },
}))

import { SplashModelDownloadAction } from '../SplashModelDownloadAction'

const model: any = {
  model_name: 'Qwen4-35B-A3B-GGUF',
  developer: 'unsloth',
  is_mlx: false,
  mmproj_models: [],
  specQuants: [],
}

describe('SplashModelDownloadAction', () => {
  beforeEach(() => vi.clearAllMocks())

  it('downloads the selected GGUF variant through the Splash engine', async () => {
    render(
      <SplashModelDownloadAction
        model={model}
        variant={{ model_id: 'qwen4-q4', path: 'https://huggingface.co/unsloth/Qwen4/resolve/main/model.gguf' }}
      />
    )
    fireEvent.click(screen.getByText('Splash'))
    await waitFor(() =>
      expect(hoisted.importMock).toHaveBeenCalledWith('qwen4-q4', {
        modelPath: 'https://huggingface.co/unsloth/Qwen4/resolve/main/model.gguf',
        mmprojPath: undefined,
        specDraftPath: undefined,
        specDraftKind: undefined,
      })
    )
    expect(hoisted.addLocal).toHaveBeenCalledWith('splash:qwen4-q4')
  })

  it('renders nothing for a GGUF model without a variant', () => {
    const { container } = render(<SplashModelDownloadAction model={model} />)
    expect(container).toBeEmptyDOMElement()
  })
})
