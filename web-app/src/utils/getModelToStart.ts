import { localStorageKey } from '@/constants/localStorage'
import type { ModelInfo } from '@janhq/core'

export const getLastUsedModel = (): {
  provider: string
  model: string
} | null => {
  try {
    const stored = localStorage.getItem(localStorageKey.lastUsedModel)
    return stored ? JSON.parse(stored) : null
  } catch (error) {
    console.debug('Failed to get last used model from localStorage:', error)
    return null
  }
}

// Local engines in preference order; a Mac with only MLX/Splash models
// installed should still start one instead of nothing.
const firstLocalModel = (
  getProviderByName: (name: string) => ModelProvider | undefined
): { model: string; provider: ModelProvider } | null => {
  for (const id of ['llamacpp', 'mlx', 'splash']) {
    const provider = getProviderByName(id)
    const model = provider?.models?.find((m) => !m.embedding)
    if (provider && model) return { model: model.id, provider }
  }
  return null
}

// Helper function to determine which model to start
export const getModelToStart = (params: {
  selectedModel?: ModelInfo | null
  selectedProvider?: string | null
  getProviderByName: (name: string) => ModelProvider | undefined
}): { model: string; provider: ModelProvider } | null => {
  const { selectedModel, selectedProvider, getProviderByName } = params

  // Use last used model if available
  const lastUsedModel = getLastUsedModel()
  if (lastUsedModel) {
    const provider = getProviderByName(lastUsedModel.provider)
    if (provider && provider.models.some((m) => m.id === lastUsedModel.model)) {
      return { model: lastUsedModel.model, provider }
    } else {
      // Last used model not found: fall back to the first local model.
      const fallback = firstLocalModel(getProviderByName)
      if (fallback) return fallback
    }
  }

  // Use selected model if available
  if (selectedModel && selectedProvider) {
    const provider = getProviderByName(selectedProvider)
    if (provider) {
      return { model: selectedModel.id, provider }
    }
  }

  // First local model (llama.cpp, then MLX, then Splash).
  return firstLocalModel(getProviderByName)
}
