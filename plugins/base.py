from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from common.models import SubtitleSegment, TranslationStyle

class BasePlugin(ABC):
    """
    Base class for all plugins. Defines common plugin metadata.
    """
    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """
        Returns the unique identifier for the plugin (e.g., 'faster_whisper').
        """
        pass

    @classmethod
    @abstractmethod
    def get_description(cls) -> str:
        """
        Returns a human-readable description of the plugin.
        """
        pass


class BaseSeparator(BasePlugin):
    """
    Abstract interface for audio source separation (e.g., vocals vs background).
    """
    @abstractmethod
    def separate(
        self, 
        audio_path: str, 
        output_dir: str, 
        model_path: Optional[str] = None,
        device: str = "cpu"
    ) -> Dict[str, str]:
        """
        Separates the audio file into vocals and background stems.
        
        Args:
            audio_path: Path to the input audio file.
            output_dir: Directory where stems should be written.
            model_path: Optional file or folder path for the model.
            device: Execution device, e.g. "cuda" or "cpu".
            
        Returns:
            Dict mapping stem names to absolute file paths.
            Must contain keys: "vocals" and "background".
        """
        pass


class BaseASR(BasePlugin):
    """
    Abstract interface for Automatic Speech Recognition (Transcription).
    """
    @abstractmethod
    def transcribe(
        self, 
        audio_path: str, 
        language: str, 
        model_path: Optional[str] = None,
        device: str = "cpu"
    ) -> List[SubtitleSegment]:
        """
        Transcribes the vocals audio file into a list of SubtitleSegments.
        
        Args:
            audio_path: Path to the input vocals audio track.
            language: Language code to transcribe (e.g., 'en', 'fr').
            model_path: Optional file or folder path for the Whisper model.
            device: Execution device, e.g. "cuda" or "cpu".
            
        Returns:
            List of SubtitleSegment instances with timestamps.
        """
        pass


class BaseTranslator(BasePlugin):
    """
    Abstract interface for translation engines.
    """
    @abstractmethod
    def translate(
        self, 
        segments: List[SubtitleSegment], 
        style: TranslationStyle, 
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> List[SubtitleSegment]:
        """
        Translates a list of SubtitleSegments into the target language in-context.
        
        Args:
            segments: List of subtitle segments to translate.
            style: Translation style (faithful, natural, or dub).
            model_path: Optional file path to the GGUF translation model.
            config: Additional model configuration (context size, temperature, etc.)
            
        Returns:
            A new list of SubtitleSegments with populated translated_text fields.
        """
        pass


class BaseTTS(BasePlugin):
    """
    Abstract interface for Text-To-Speech (Voice Synthesis).
    """
    @abstractmethod
    def synthesize(
        self, 
        text: str, 
        output_path: str, 
        speaker_id: Optional[str] = None,
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> float:
        """
        Synthesizes the text to an audio file.
        
        Args:
            text: The text to read (in target language, i.e., Vietnamese).
            output_path: Target path to write the WAV audio clip.
            speaker_id: ID of the speaker voice to use.
            model_path: Optional path to the TTS model file.
            config: Additional synthesis parameters.
            
        Returns:
            The actual duration of the generated audio clip in seconds.
        """
        pass
