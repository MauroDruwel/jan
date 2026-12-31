import { describe, expect, it, vi, beforeEach } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { DialogDeleteModel } from '../DeleteModel'

const deleteModelMock = vi.fn()
const getProvidersMock = vi.fn()
const setProvidersMock = vi.fn()
const deleteModelCacheMock = vi.fn()
const removeFavoriteMock = vi.fn()
const toastSuccessMock = vi.fn()
const toastErrorMock = vi.fn()

vi.mock('@/hooks/useServiceHub', () => ({
  useServiceHub: () => ({
    models: () => ({ deleteModel: deleteModelMock }),
    providers: () => ({ getProviders: getProvidersMock }),
  }),
}))

vi.mock('@/hooks/useModelProvider', () => ({
  useModelProvider: () => ({
    setProviders: setProvidersMock,
    deleteModel: deleteModelCacheMock,
  }),
}))

vi.mock('@/hooks/useFavoriteModel', () => ({
  useFavoriteModel: () => ({ removeFavorite: removeFavoriteMock }),
}))

vi.mock('sonner', () => ({
  toast: {
    success: (...args: unknown[]) => toastSuccessMock(...args),
    error: (...args: unknown[]) => toastErrorMock(...args),
  },
}))

vi.mock('@/i18n/react-i18next-compat', () => ({
  useTranslation: () => ({
    t: (key: string) => key,
  }),
}))

const provider = {
  provider: 'splash',
  active: true,
  models: [{ id: 'live-only', name: 'live-only' }],
  settings: [],
} as unknown as ModelProvider

describe('DialogDeleteModel', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('keeps state intact and shows an error toast when deleteModel rejects', async () => {
    deleteModelMock.mockRejectedValueOnce(
      new Error('Model live-only is served externally by Splash')
    )
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {})

    render(<DialogDeleteModel provider={provider} modelId="live-only" />)
    fireEvent.click(screen.getByRole('button', { name: 'providers:deleteModel.delete' }))
    fireEvent.click(screen.getByRole('button', { name: 'providers:deleteModel.delete' }))

    await waitFor(() => {
      expect(toastErrorMock).toHaveBeenCalledWith(
        'providers:deleteModel.title',
        expect.objectContaining({
          description: 'Model live-only is served externally by Splash',
        })
      )
    })
    expect(removeFavoriteMock).not.toHaveBeenCalled()
    expect(deleteModelCacheMock).not.toHaveBeenCalled()
    expect(toastSuccessMock).not.toHaveBeenCalled()
    errSpy.mockRestore()
  })

  it('removes favorite and store cache only after deleteModel succeeds', async () => {
    deleteModelMock.mockResolvedValueOnce(undefined)
    getProvidersMock.mockResolvedValueOnce([provider])

    render(<DialogDeleteModel provider={provider} modelId="live-only" />)
    fireEvent.click(screen.getByRole('button', { name: 'providers:deleteModel.delete' }))
    fireEvent.click(screen.getByRole('button', { name: 'providers:deleteModel.delete' }))

    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalled()
    })
    expect(removeFavoriteMock).toHaveBeenCalledWith('live-only')
    expect(deleteModelCacheMock).toHaveBeenCalledWith('live-only')
    expect(setProvidersMock).toHaveBeenCalledWith([
      expect.objectContaining({ provider: 'splash', models: [] }),
    ])
  })
})
