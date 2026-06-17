import os
import wave
from typing import Any, Dict, Optional
from common.logging import get_logger
from plugins.base import BaseTTS
from plugins.registry import PluginRegistry

logger = get_logger("plugins.piper_tts")

@PluginRegistry.register_tts()
class PiperTTS(BaseTTS):
    """
    Offline Text-To-Speech synthesizer using Piper ONNX.
    """
    def __init__(self) -> None:
        self.voice = None
        self.loaded_model_path = None

    @classmethod
    def get_name(cls) -> str:
        return "piper"

    @classmethod
    def get_description(cls) -> str:
        return "Offline voice synthesis using Piper ONNX local voice models."

    def synthesize(
        self, 
        text: str, 
        output_path: str, 
        speaker_id: Optional[str] = None,
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> float:
        """
        Synthesizes Vietnamese text to output_path and returns the actual audio duration in seconds.
        """
        if not model_path:
            raise ValueError("An ONNX model path must be specified for PiperTTS.")

        from piper import PiperVoice, SynthesisConfig

        # 1. Lazy load Piper voice model
        if self.voice is None or self.loaded_model_path != model_path:
            logger.info("Loading Piper TTS voice model", model=model_path)
            
            # Detect config path if not provided (usually same base name as model, replacing .onnx with .onnx.json)
            config_path = model_path + ".json"
            if not os.path.exists(config_path):
                config_path = None

            # Enforce CUDA if requested in config or fallback to CPU
            use_cuda = False
            if config:
                use_cuda = config.get("use_cuda", False)

            try:
                self.voice = PiperVoice.load(
                    model_path=model_path,
                    config_path=config_path,
                    use_cuda=use_cuda
                )
                self.loaded_model_path = model_path
            except Exception as e:
                logger.error("Failed to load Piper voice model", model=model_path, error=str(e))
                raise e

        # 2. Build synthesis config
        speaker_idx = 0
        if speaker_id:
            try:
                speaker_idx = int(speaker_id)
            except ValueError:
                logger.warning(f"Invalid speaker_id '{speaker_id}', defaulting to 0")

        _cfg = config or {}
        syn_config = SynthesisConfig(
            speaker_id=speaker_idx,
            length_scale=_cfg.get("length_scale", None),   # None = model default speed
            noise_scale=_cfg.get("noise_scale", None),
            noise_w_scale=_cfg.get("noise_w_scale", None),
            volume=_cfg.get("volume", 1.0),
        )

        logger.debug("Synthesizing speech", text=text, output=output_path)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # 3. Synthesize and write WAV file
        # Using wave module as done in piper.__main__.py
        with wave.open(output_path, "wb") as wav_file:
            wav_params_set = False
            
            # Piper voice synthesis returns generator yielding AudioChunks
            for i, audio_chunk in enumerate(self.voice.synthesize(text, syn_config)):
                if not wav_params_set:
                    wav_file.setframerate(audio_chunk.sample_rate)
                    wav_file.setsampwidth(audio_chunk.sample_width)
                    wav_file.setnchannels(audio_chunk.sample_channels)
                    wav_params_set = True

                wav_file.writeframes(audio_chunk.audio_int16_bytes)

        # 4. Measure duration from the generated WAV file
        duration = 0.0
        if os.path.exists(output_path):
            with wave.open(output_path, "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                duration = frames / float(rate)

        logger.info("Speech synthesis completed", duration_seconds=duration, path=output_path)
        return duration

    def close(self) -> None:
        """
        Explicitly free references to release VRAM/RAM.
        """
        logger.debug("Releasing Piper model references")
        self.voice = None
        self.loaded_model_path = None
