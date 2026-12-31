import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { route } from '@/constants/routes'
import { useDownloadStore } from '@/hooks/useDownloadStore'
import { useGeneralSetting } from '@/hooks/useGeneralSetting'
import { useModelProvider } from '@/hooks/useModelProvider'
import { useServiceHub } from '@/hooks/useServiceHub'
import { useTranslation } from '@/i18n'
import { pickSpecSibling } from '@/lib/specDraft'
import { sanitizeModelId } from '@/lib/utils'
import type { CatalogModel } from '@/services/models/types'
import { DownloadEvent, EngineManager, events } from '@janhq/core'
import { useNavigate } from '@tanstack/react-router'
import { memo, useCallback, useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'

type Props = {
  model: CatalogModel
  variant?: { model_id: string; path: string }
}

/**
 * Hub download parity for Splash (PR2 in the Splash stack).
 * GGUF variants download the selected quant (+ mmproj/spec sidecars);
 * MLX catalog models download the repo files, mirroring MlxModelDownloadAction.
 * The Splash engine owns storage under splash/models/<id>/ via engine.import.
 */
export const SplashModelDownloadAction = memo(({ model, variant }: Props) => {
  const serviceHub = useServiceHub()
  const { t } = useTranslation()
  const navigate = useNavigate()
  const huggingfaceToken = useGeneralSetting((s) => s.huggingfaceToken)
  const { downloads, localDownloadingModels, addLocalDownloadingModel, removeLocalDownloadingModel } =
    useDownloadStore()
  const [isDownloaded, setDownloaded] = useState(false)

  const modelName = model.model_name.split('/').pop() ?? model.model_name
  const modelId = variant?.model_id ?? sanitizeModelId(modelName)
  // Namespace the download-store key so a Splash download of the same quant
  // does not collide with the llama.cpp download state for that model_id.
  const downloadKey = `splash:${modelId}`

  const downloadProcesses = useMemo(
    () =>
      Object.values(downloads).map((d) => ({
        id: d.name,
        progress: d.progress,
      })),
    [downloads]
  )
  const isDownloading =
    localDownloadingModels.has(downloadKey) ||
    downloadProcesses.some((e) => e.id === modelId)
  const downloadProgress =
    downloadProcesses.find((e) => e.id === modelId)?.progress || 0

  const downloadedModelId = useMemo(() => {
    const provider = useModelProvider.getState().getProviderByName('splash')
    return (
      provider?.models.find(
        (m: { id: string }) =>
          m.id === modelId || m.id === `${model.developer}/${sanitizeModelId(modelId)}`
      )?.id || modelId
    )
  }, [modelId, model.developer])

  useEffect(() => {
    const provider = useModelProvider.getState().getProviderByName('splash')
    setDownloaded(
      !!provider?.models.some(
        (m: { id: string }) =>
          m.id === modelId || m.id === `${model.developer}/${sanitizeModelId(modelId)}`
      )
    )
  }, [modelId, model.developer])

  useEffect(() => {
    const onSuccess = (state: { modelId: string }) => {
      if (state.modelId === modelId) setDownloaded(true)
    }
    events.on(DownloadEvent.onFileDownloadAndVerificationSuccess, onSuccess)
    return () => {
      events.off(DownloadEvent.onFileDownloadAndVerificationSuccess, onSuccess)
    }
  }, [modelId])

  const handleUseModel = useCallback(() => {
    navigate({
      to: route.home,
      params: {},
      search: { threadModel: { id: downloadedModelId, provider: 'splash' } },
    })
  }, [navigate, downloadedModelId])

  const handleDownload = useCallback(async () => {
    addLocalDownloadingModel(downloadKey)
    try {
      const engine = EngineManager.instance().get('splash')
      if (!engine) throw new Error('Splash engine not found')
      if (variant) {
        const mmprojPath = (
          model.mmproj_models?.find((e) => e.model_id.toLowerCase() === 'mmproj-f16') ||
          model.mmproj_models?.[0]
        )?.path
        const specDraft = pickSpecSibling(model.specQuants, variant)
        await engine.import(modelId, {
          modelPath: variant.path,
          mmprojPath,
          specDraftPath: specDraft?.quant.path,
          specDraftKind: specDraft?.kind,
        })
      } else {
        const modelPath = `${model.developer}/${modelName}`
        const repoInfo = await serviceHub
          .models()
          .fetchHuggingFaceRepo(modelPath, huggingfaceToken)
        const files = repoInfo?.siblings ?? []
        const main = files.find((f) => f.rfilename.toLowerCase().endsWith('.safetensors'))
        if (!main) throw new Error('No safetensors file found in repository')
        await engine.import(modelId, {
          modelPath: `https://huggingface.co/${modelPath}/resolve/main/${main.rfilename}`,
          files: files
            .filter((f) => f.rfilename !== main.rfilename)
            .map((f) => ({
              url: `https://huggingface.co/${modelPath}/resolve/main/${f.rfilename}`,
              filename: f.rfilename,
            })),
        })
      }
    } catch (error) {
      removeLocalDownloadingModel(downloadKey)
      toast.error('Failed to download Splash model', {
        description: error instanceof Error ? error.message : 'Unknown error',
      })
    }
  }, [addLocalDownloadingModel, downloadKey, model, modelId, modelName, removeLocalDownloadingModel, serviceHub, huggingfaceToken, variant])

  if (!variant && !model.is_mlx) return null
  if (isDownloading && !isDownloaded) {
    return (
      <div className="flex items-center gap-2 w-20" title="Splash">
        <Progress className="border" value={downloadProgress * 100} />
        <span className="text-xs text-center text-muted-foreground">
          {Math.round(downloadProgress * 100)}%
        </span>
      </div>
    )
  }
  if (isDownloaded) {
    return (
      <Button variant="default" size="sm" onClick={handleUseModel} data-test-id={`hub-splash-${modelId}`}>
        {t('hub:newChat')} · Splash
      </Button>
    )
  }
  return (
    <Button
      variant="outline"
      size="sm"
      onClick={handleDownload}
      data-test-id={`hub-splash-${modelId}`}
      title="Download for Splash (Apple Silicon M3+, macOS 26.4+)"
    >
      Splash
    </Button>
  )
})
