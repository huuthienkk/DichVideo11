import gc
import sys
from typing import Any, Callable, Optional, TypeVar
from common.model_manager import BaseModelManager
from common.logging import get_logger

logger = get_logger("pipeline.model_manager")

T = TypeVar("T")

class ModelManager(BaseModelManager):
    """
    Concrete implementation of BaseModelManager. Manages single-model GPU residency,
    running GC and clearing torch CUDA caches on unload to reclaim GPU VRAM.
    """
    def __init__(self) -> None:
        self._active_model_id: Optional[str] = None
        self._active_model_instance: Optional[Any] = None

    def load_model(self, model_id: str, loader_fn: Callable[[], Any]) -> Any:
        # If the requested model is already loaded, reuse it
        if self._active_model_id == model_id:
            logger.info("Model already active, reusing cached instance", model_id=model_id)
            return self._active_model_instance

        # Unload active model if a different one is loaded
        if self._active_model_id is not None:
            logger.info(
                "Unloading active model to prevent VRAM overlap",
                active_model_id=self._active_model_id,
                requested_model_id=model_id
            )
            self.unload_active_model()

        # Load the new model
        logger.info("Loading model into memory/GPU", model_id=model_id)
        try:
            instance = loader_fn()
            self._active_model_id = model_id
            self._active_model_instance = instance
            return instance
        except Exception as e:
            logger.error("Failed to load model", model_id=model_id, error=str(e))
            self.unload_active_model()
            raise e

    def unload_active_model(self) -> None:
        if self._active_model_id is None:
            return

        model_id = self._active_model_id
        logger.info("Initiating explicit model unload and memory cleanup", model_id=model_id)

        # 1. Attempt to close library bindings/handles if support is available
        instance = self._active_model_instance
        
        # Try calling typical clean/close methods on the object
        for close_method_name in ("close", "unload", "free"):
            if hasattr(instance, close_method_name):
                method = getattr(instance, close_method_name)
                if callable(method):
                    try:
                        method()
                        logger.debug(f"Called {close_method_name}() on model", model_id=model_id)
                    except Exception as e:
                        logger.warning(f"Error calling {close_method_name}() on model", model_id=model_id, error=str(e))
                    break

        # 2. Delete Python references
        self._active_model_instance = None
        self._active_model_id = None

        # 3. Force Python Garbage Collection
        gc.collect()

        # 4. Free PyTorch CUDA VRAM cache if torch is imported
        if "torch" in sys.modules:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info("PyTorch CUDA cache cleared successfully")
            except Exception as e:
                logger.warning("Failed to clear PyTorch CUDA VRAM cache", error=str(e))
        
        # 5. Free ctranslate2 VRAM if ctranslate2 is in memory
        if "ctranslate2" in sys.modules:
            try:
                import ctranslate2
                # Force ctranslate2 to free its cached allocator blocks
                # Note: ctranslate2 doesn't have a direct clear_cache function, 
                # but removing python references and gc.collect() works, and
                # calling torch.cuda.empty_cache() frees the underlying cuda allocator.
                pass
            except Exception:
                pass

    def get_active_model_id(self) -> Optional[str]:
        return self._active_model_id

    def execute_with_model(self, model_id: str, loader_fn: Callable[[], Any], task_fn: Callable[[Any], T]) -> T:
        model = self.load_model(model_id, loader_fn)
        logger.debug("Executing task using loaded model", model_id=model_id)
        try:
            return task_fn(model)
        except Exception as e:
            logger.error("Error during task execution with model", model_id=model_id, error=str(e))
            raise e
