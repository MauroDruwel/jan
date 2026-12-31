import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { useModelProvider } from '@/hooks/useModelProvider'
import { useServiceHub } from '@/hooks/useServiceHub'

import { IconTrash } from '@tabler/icons-react'

import { useState, useEffect } from 'react'
import { toast } from 'sonner'
import { useTranslation } from '@/i18n/react-i18next-compat'
import { useFavoriteModel } from '@/hooks/useFavoriteModel'

type DialogDeleteModelProps = {
  provider: ModelProvider
  modelId?: string
}

export const DialogDeleteModel = ({
  provider,
  modelId,
}: DialogDeleteModelProps) => {
  const { t } = useTranslation()
  const [selectedModelId, setSelectedModelId] = useState<string>('')
  const { setProviders, deleteModel: deleteModelCache } = useModelProvider()
  const { removeFavorite } = useFavoriteModel()
  const serviceHub = useServiceHub()

  const removeModel = async () => {
    const modelToDelete = selectedModelId
    if (!modelToDelete) return
    try {
      await serviceHub.models().deleteModel(modelToDelete, provider.provider)
      // Only mutate favorites/store cache after the backend confirms removal;
      // live-only Splash models reject delete and must remain visible.
      removeFavorite(modelToDelete)
      deleteModelCache(modelToDelete)
      try {
        const providers = await serviceHub.providers().getProviders()
        const filteredProviders = providers.map((p) => ({
          ...p,
          models: p.models.filter((model) => model.id !== modelToDelete),
        }))
        setProviders(filteredProviders)
      } catch (err) {
        console.error('Failed to refresh providers after delete:', err)
      }
      toast.success(
        t('providers:deleteModel.title', { modelId: modelToDelete }),
        {
          id: `delete-model-${modelToDelete}`,
          description: t('providers:deleteModel.success', {
            modelId: modelToDelete,
          }),
        }
      )
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      console.error(`Failed to delete model ${modelToDelete}:`, err)
      toast.error(
        t('providers:deleteModel.title', { modelId: modelToDelete }),
        {
          id: `delete-model-error-${modelToDelete}`,
          description: message,
        }
      )
    }
  }

  // Initialize with the provided model ID or the first model if available
  useEffect(() => {
    if (modelId) {
      setSelectedModelId(modelId)
    } else if (provider.models && provider.models.length > 0) {
      setSelectedModelId(provider.models[0].id)
    }
  }, [provider, modelId])

  // Get the currently selected model
  const selectedModel = provider.models.find(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (m: any) => m.id === selectedModelId
  )

  if (!selectedModel) {
    return null
  }

  return (
    <Dialog>
      <Tooltip>
        <TooltipTrigger asChild>
          <DialogTrigger asChild>
            <div
              role="button"
              tabIndex={0}
              aria-label={t('providers:deleteModel.delete')}
              className="size-6 cursor-pointer flex items-center justify-center rounded transition-all duration-200 ease-in-out hover:bg-main-view-fg/8"
            >
              <IconTrash size={18} className="text-muted-foreground" />
            </div>
          </DialogTrigger>
        </TooltipTrigger>
        <TooltipContent>
          <p>{t('providers:deleteModel.delete')}</p>
        </TooltipContent>
      </Tooltip>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>
            {t('providers:deleteModel.title', { modelId: selectedModel.id })}
          </DialogTitle>
          <DialogDescription>
            {selectedModel.imported
              ? t('providers:deleteModel.importedDescription')
              : t('providers:deleteModel.description')}
          </DialogDescription>
        </DialogHeader>

        <DialogFooter className="mt-2">
          <DialogClose asChild>
            <Button variant="ghost" size="sm">
              {t('providers:deleteModel.cancel')}
            </Button>
          </DialogClose>
          <DialogClose asChild>
            <Button variant="destructive" size="sm" onClick={removeModel} autoFocus>
              {selectedModel.imported
                ? t('providers:deleteModel.removeFromJan')
                : t('providers:deleteModel.delete')}
            </Button>
          </DialogClose>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
