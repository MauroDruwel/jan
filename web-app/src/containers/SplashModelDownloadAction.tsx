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
 *
 * Download state is keyed `splash/<modelId>` everywhere (local set, progress
 * store, engine events): Splash shares GGUF quant ids with llama.cpp and MLX
 * repo ids with the MLX engine, so a bare id would collide across engines.
 */
export const SplashModelDownloadAction = memo(({ model, variant }: Props) => {
  const serviceHub = useServiceHub()
  const { t } = useTranslation()
  const navigate = useNavigate()
  const huggingfaceToken = useGeneralSetting((s) => s.huggingfaceToken)
  const { downloads, localDownloadingModels, addLocalDownloadingModel, removeLocalDownloadingModel } =
    useDownloadStore()
  // Subscribe to the Splash provider's model list so downloaded detection
  // reacts to provider refreshes (initial load, import, delete) instead of
  // reading a one-shot snapshot at mount.
  const splashModels = useModelProvider(
    (s) => s.getProviderByName('splash')?.models
  )
  // Set on this engine's completion event, cleared once the provider list
  // confirms the model, so a later delete is reflected again.
  const [justDownloaded, setJustDownloaded] = useState(false)

  // An MLX catalog model downloads its repo files even when the hub row
  // passes a quant variant (mixed repos); the variant path is GGUF-only.
  const effectiveVariant = model.is_mlx ? undefined : variant
  const modelName = model.model_name.split('/').pop() ?? model.model_name
  const modelId = effectiveVariant?.model_id ?? sanitizeModelId(modelName)
  const downloadKey = `splash/${modelId}`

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
    downloadProcesses.some((e) => e.id === downloadKey)
  const downloadProgress =
    downloadProcesses.find((e) => e.id === downloadKey)?.progress || 0

  const downloadedModel = splashModels?.find(
    (m: { id: string }) =>
      m.id === modelId ||
      m.id === `${model.developer}/${sanitizeModelId(modelId)}`
  )
  const isDownloaded = !!downloadedModel || justDownloaded
  const downloadedModelId = downloadedModel?.id || modelId

  useEffect(() => {
    if (downloadedModel) setJustDownloaded(false)
  }, [downloadedModel])

  useEffect(() => {
    const onSuccess = (state: { modelId: string }) => {
      if (state.modelId === downloadKey) setJustDownloaded(true)
    }
    events.on(DownloadEvent.onFileDownloadAndVerificationSuccess, onSuccess)
    return () => {
      events.off(DownloadEvent.onFileDownloadAndVerificationSuccess, onSuccess)
    }
  }, [downloadKey])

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
      if (effectiveVariant) {
        const mmprojPath = (
          model.mmproj_models?.find((e) => e.model_id.toLowerCase() === 'mmproj-f16') ||
          model.mmproj_models?.[0]
        )?.path
        const specDraft = pickSpecSibling(model.specQuants, effectiveVariant)
        await engine.import(modelId, {
          modelPath: effectiveVariant.path,
          mmprojPath,
          specDraftPath: specDraft?.quant.path,
          specDraftKind: specDraft?.kind,
        })
      } else {
        const modelPath = `${model.developer}/${modelName}`
        const repoInfo = await serviceHub
          .models()
          .fetchHuggingFaceRepo(modelPath, huggingfaceToken)
        if (!repoInfo?.siblings) {
          throw new Error('Failed to fetch repository files')
        }
        const files = repoInfo.siblings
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
      toast.error('Failed to download Splash model', {
        description: error instanceof Error ? error.message : 'Unknown error',
      })
    } finally {
      // engine.import resolves only after the download finishes, is
      // cancelled, or fails, so the local flag never outlives the attempt.
      // (The global download-event handler also clears it; this covers a
      // cancel, which resolves without an error.)
      removeLocalDownloadingModel(downloadKey)
    }
  }, [addLocalDownloadingModel, downloadKey, effectiveVariant, model, modelId, modelName, removeLocalDownloadingModel, serviceHub, huggingfaceToken])

  if (!effectiveVariant && !model.is_mlx) return null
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
