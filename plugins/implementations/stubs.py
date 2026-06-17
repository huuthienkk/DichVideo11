import os
import wave
from typing import Any, Dict, List, Optional
from common.models import SubtitleSegment, TranslationStyle
from plugins.base import BaseASR, BaseSeparator, BaseTranslator, BaseTTS
from plugins.registry import PluginRegistry

def write_dummy_wav(path: str, duration: float = 1.0) -> None:
    """
    Writes a dummy 16-bit PCM WAV file containing silence.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        n_frames = int(44100 * duration)
        w.writeframes(b'\x00' * (n_frames * 2))


@PluginRegistry.register_separator()
class StubSeparator(BaseSeparator):
    @classmethod
    def get_name(cls) -> str:
        return "stub_separator"

    @classmethod
    def get_description(cls) -> str:
        return "Stub separator that creates empty audio stems for testing."

    def separate(
        self, 
        audio_path: str, 
        output_dir: str, 
        model_path: Optional[str] = None,
        device: str = "cpu"
    ) -> Dict[str, str]:
        vocals_path = os.path.join(output_dir, "vocals.wav")
        bg_path = os.path.join(output_dir, "background.wav")
        
        # Write dummy 2-second WAVs
        write_dummy_wav(vocals_path, 2.0)
        write_dummy_wav(bg_path, 2.0)
        
        return {
            "vocals": vocals_path,
            "background": bg_path
        }


@PluginRegistry.register_asr()
class StubASR(BaseASR):
    @classmethod
    def get_name(cls) -> str:
        return "stub_asr"

    @classmethod
    def get_description(cls) -> str:
        return "Stub ASR that returns dummy transcribed segments."

    def transcribe(
        self, 
        audio_path: str, 
        language: str, 
        model_path: Optional[str] = None,
        device: str = "cpu"
    ) -> List[SubtitleSegment]:
        return [
            SubtitleSegment(index=1, start=0.0, end=2.0, text="Hello world"),
            SubtitleSegment(index=2, start=2.5, end=4.5, text="This is a test video"),
            SubtitleSegment(index=3, start=5.0, end=7.0, text="Thank you for watching"),
        ]


@PluginRegistry.register_translator()
class StubTranslator(BaseTranslator):
    @classmethod
    def get_name(cls) -> str:
        return "stub_translator"

    @classmethod
    def get_description(cls) -> str:
        return "Stub translator that translates by appending a style indicator."

    def translate(
        self, 
        segments: List[SubtitleSegment], 
        style: TranslationStyle, 
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> List[SubtitleSegment]:
        translated = []
        for seg in segments:
            translated_text = f"{seg.text} [VN-{style.value}]"
            translated.append(
                SubtitleSegment(
                    index=seg.index,
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    translated_text=translated_text
                )
            )
        return translated


@PluginRegistry.register_tts()
class StubTTS(BaseTTS):
    @classmethod
    def get_name(cls) -> str:
        return "stub_tts"

    @classmethod
    def get_description(cls) -> str:
        return "Stub TTS that generates silence WAVs based on text length."

    def synthesize(
        self, 
        text: str, 
        output_path: str, 
        speaker_id: Optional[str] = None,
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> float:
        # Simulate duration proportional to text length (0.1s per char, minimum 1s)
        duration = max(1.0, len(text) * 0.1)
        write_dummy_wav(output_path, duration)
        return duration
