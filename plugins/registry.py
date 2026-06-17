import importlib
import os
import pkgutil
import sys
from typing import Dict, List, Type, TypeVar
from common.logging import get_logger
from plugins.base import BaseASR, BaseSeparator, BaseTranslator, BaseTTS, BasePlugin

logger = get_logger("plugins.registry")

T = TypeVar("T", bound=BasePlugin)

class PluginRegistry:
    """
    Global registry for pipeline stages. Supports registration via decorators
    and on-demand plugin retrieval.
    """
    _separators: Dict[str, Type[BaseSeparator]] = {}
    _asrs: Dict[str, Type[BaseASR]] = {}
    _translators: Dict[str, Type[BaseTranslator]] = {}
    _tts_engines: Dict[str, Type[BaseTTS]] = {}

    @classmethod
    def register_separator(cls) -> lambda x: x:
        def decorator(subclass: Type[BaseSeparator]) -> Type[BaseSeparator]:
            name = subclass.get_name()
            cls._separators[name] = subclass
            logger.info("Registered Separator plugin", plugin_name=name)
            return subclass
        return decorator

    @classmethod
    def register_asr(cls) -> lambda x: x:
        def decorator(subclass: Type[BaseASR]) -> Type[BaseASR]:
            name = subclass.get_name()
            cls._asrs[name] = subclass
            logger.info("Registered ASR plugin", plugin_name=name)
            return subclass
        return decorator

    @classmethod
    def register_translator(cls) -> lambda x: x:
        def decorator(subclass: Type[BaseTranslator]) -> Type[BaseTranslator]:
            name = subclass.get_name()
            cls._translators[name] = subclass
            logger.info("Registered Translator plugin", plugin_name=name)
            return subclass
        return decorator

    @classmethod
    def register_tts(cls) -> lambda x: x:
        def decorator(subclass: Type[BaseTTS]) -> Type[BaseTTS]:
            name = subclass.get_name()
            cls._tts_engines[name] = subclass
            logger.info("Registered TTS plugin", plugin_name=name)
            return subclass
        return decorator

    @classmethod
    def get_separator(cls, name: str) -> Type[BaseSeparator]:
        if name not in cls._separators:
            raise KeyError(f"Separator plugin '{name}' not found. Registered: {list(cls._separators.keys())}")
        return cls._separators[name]

    @classmethod
    def get_asr(cls, name: str) -> Type[BaseASR]:
        if name not in cls._asrs:
            raise KeyError(f"ASR plugin '{name}' not found. Registered: {list(cls._asrs.keys())}")
        return cls._asrs[name]

    @classmethod
    def get_translator(cls, name: str) -> Type[BaseTranslator]:
        if name not in cls._translators:
            raise KeyError(f"Translator plugin '{name}' not found. Registered: {list(cls._translators.keys())}")
        return cls._translators[name]

    @classmethod
    def get_tts(cls, name: str) -> Type[BaseTTS]:
        if name not in cls._tts_engines:
            raise KeyError(f"TTS plugin '{name}' not found. Registered: {list(cls._tts_engines.keys())}")
        return cls._tts_engines[name]

    @classmethod
    def list_separators(cls) -> List[str]:
        return list(cls._separators.keys())

    @classmethod
    def list_asrs(cls) -> List[str]:
        return list(cls._asrs.keys())

    @classmethod
    def list_translators(cls) -> List[str]:
        return list(cls._translators.keys())

    @classmethod
    def list_tts(cls) -> List[str]:
        return list(cls._tts_engines.keys())


def discover_plugins(package_name: str = "plugins.implementations") -> None:
    """
    Dynamic discovery of plugins in the specified package. Iterates over submodules
    and imports them to trigger decorators.
    """
    # Ensure package root is importable (adds d:\Code\DichVideo to sys.path if needed)
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

    try:
        package = importlib.import_module(package_name)
    except ImportError as e:
        logger.warning(f"Could not import plugin package: {package_name}", error=str(e))
        return

    path = getattr(package, "__path__", None)
    if not path:
        return

    # Iterate modules and import them
    for _, module_name, is_pkg in pkgutil.iter_modules(path):
        full_module_name = f"{package_name}.{module_name}"
        try:
            importlib.import_module(full_module_name)
            if is_pkg:
                discover_plugins(full_module_name)
        except Exception as e:
            logger.error(f"Error importing plugin module: {full_module_name}", error=str(e))
