from typing import List, Optional
from common.models import SubtitleSegment
from common.logging import get_logger
from plugins.base import BaseASR
from plugins.registry import PluginRegistry

logger = get_logger("plugins.whisper_asr")

@PluginRegistry.register_asr()
class FasterWhisperASR(BaseASR):
    """
    Automatic Speech Recognition using Faster-Whisper (ctranslate2 backend).
    """
    def __init__(self) -> None:
        self.model = None
        self.loaded_model_path = None
        self.loaded_device = None

    @classmethod
    def get_name(cls) -> str:
        return "faster_whisper"

    @classmethod
    def get_description(cls) -> str:
        return "Fast speech transcription using Faster-Whisper (ctranslate2 optimized)."

    def transcribe(
        self, 
        audio_path: str, 
        language: str, 
        model_path: Optional[str] = None,
        device: str = "cpu"
    ) -> List[SubtitleSegment]:
        """
        Transcribes vocal audio using Whisper.
        """
        from faster_whisper import WhisperModel

        model_id = model_path if model_path else "base"
        device_arg = "cuda" if device == "cuda" else "cpu"
        
        # Determine compute type based on device
        compute_type = "float16" if device_arg == "cuda" else "int8"
        
        # Lazy load model if configuration changed or model is not loaded yet
        if self.model is None or self.loaded_model_path != model_id or self.loaded_device != device_arg:
            logger.info("Initializing Faster-Whisper Model", model_id=model_id, device=device_arg, compute_type=compute_type)
            try:
                self.model = WhisperModel(model_id, device=device_arg, compute_type=compute_type)
                self.loaded_model_path = model_id
                self.loaded_device = device_arg
            except Exception as e:
                logger.error("Failed to load Whisper model", model_id=model_id, error=str(e))
                raise e

        logger.info("Starting transcription", audio=audio_path, language=language)
        
        # Execute transcription
        # beam_size=5 is standard for a good balance of speed and accuracy
        segments, info = self.model.transcribe(audio_path, language=language, beam_size=5)
        
        results = []
        for idx, s in enumerate(segments, 1):
            results.append(
                SubtitleSegment(
                    index=idx,
                    start=s.start,
                    end=s.end,
                    text=s.text.strip()
                )
            )
            
        logger.info("Transcription completed", segments_count=len(results), detected_language=info.language)
        return results

    def close(self) -> None:
        """
        Explicitly free references to release VRAM.
        """
        logger.debug("Releasing Faster-Whisper model references")
        self.model = None
        self.loaded_model_path = None
        self.loaded_device = None
