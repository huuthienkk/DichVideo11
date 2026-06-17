from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

class BaseModelManager(ABC):
    """
    Interface for ModelManager to orchestrate single-model GPU lifecycle,
    unloading models and calling garbage collection between pipeline stages.
    """
    @abstractmethod
    def load_model(self, model_id: str, loader_fn: Callable[[], Any]) -> Any:
        """
        Loads the model identified by model_id using loader_fn.
        If a different model is currently active, it is unloaded first.
        
        Args:
            model_id: Unique identifier for the model (e.g. "whisper_large", "llama_3_gguf")
            loader_fn: A zero-argument callable that returns the loaded model instance.
            
        Returns:
            The loaded model instance.
        """
        pass

    @abstractmethod
    def unload_active_model(self) -> None:
        """
        Unloads the currently loaded model, deletes references, and frees VRAM/RAM.
        """
        pass

    @abstractmethod
    def get_active_model_id(self) -> Optional[str]:
        """
        Returns the ID of the currently loaded model, or None if no model is loaded.
        """
        pass

    @abstractmethod
    def execute_with_model(self, model_id: str, loader_fn: Callable[[], Any], task_fn: Callable[[Any], T]) -> T:
        """
        Convenience wrapper that:
        1. Loads the specified model.
        2. Executes task_fn with the model instance.
        3. Returns the result.
        
        Note: The model is NOT automatically unloaded after execution, allowing
        multiple tasks to reuse the model within a stage. The pipeline caller must
        explicitly unload it when transitioning to a different stage.
        """
        pass
