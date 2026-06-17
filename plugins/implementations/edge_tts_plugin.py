"""
Edge TTS Plugin — Microsoft Neural TTS via edge-tts (free, requires internet).

Voice options for Vietnamese:
  - vi-VN-NamMinhNeural  (male)
  - vi-VN-HoaiMyNeural   (female)

Install: pip install edge-tts
"""

import asyncio
import concurrent.futures
import os
import re
import time
import wave
from typing import Any, Dict, Optional

from common.logging import get_logger
from plugins.base import BaseTTS
from plugins.registry import PluginRegistry

logger = get_logger("plugins.edge_tts")

# Characters that edge-tts silently ignores → produce NoAudioReceived
_PUNCT_ONLY_RE = re.compile(r"^[\s\W]+$", re.UNICODE)


def _clean_text(text: str) -> str:
    """
    Minimal cleaning before sending to edge-tts:
    - Strip leading/trailing whitespace
    - Remove invisible control characters
    - Collapse runs of whitespace
    """
    text = text.strip()
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r" {2,}", " ", text)
    return text


def _run_coroutine_in_thread(coro):
    """
    Runs an async coroutine in a fresh dedicated thread with its own event loop.
    This avoids conflicts with Streamlit's or any other running event loop.
    """
    def _thread_target():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_thread_target)
        return future.result()  # propagates exceptions


@PluginRegistry.register_tts()
class EdgeTTSPlugin(BaseTTS):
    """
    Online Text-To-Speech using Microsoft Edge TTS Neural voices.
    Requires internet connection and `edge-tts` package installed.
    """

    DEFAULT_VOICE  = "vi-VN-NamMinhNeural"
    MAX_RETRIES    = 5
    RETRY_DELAY_S  = 3.0

    def __init__(self) -> None:
        self._voice: Optional[str] = None

    @classmethod
    def get_name(cls) -> str:
        return "edge_tts"

    @classmethod
    def get_description(cls) -> str:
        return "Online Neural TTS using Microsoft Edge voices (vi-VN-NamMinhNeural / vi-VN-HoaiMyNeural)."

    def synthesize(
        self,
        text: str,
        output_path: str,
        speaker_id: Optional[str] = None,
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Synthesizes text using Edge TTS and writes a WAV file.
        Returns duration in seconds.

        Args:
            text:        Text to synthesize.
            output_path: Path where the WAV file will be saved.
            speaker_id:  Ignored (use config['voice'] instead).
            model_path:  Ignored for edge-tts (online service).
            config:      Optional dict with keys:
                           - 'voice': Edge TTS voice name (default: vi-VN-NamMinhNeural)
                           - 'rate':  Speed adjustment, e.g. "+10%" or "-20%" (default: "+0%")
                           - 'volume': Volume adjustment, e.g. "+0%" (default: "+0%")
        """
        # Rate-limiting guard: sleep briefly to avoid Microsoft anti-abuse connection drops
        time.sleep(0.4)

        try:
            import edge_tts  # noqa: F401
        except ImportError:
            raise RuntimeError(
                "edge-tts package is not installed. Run: pip install edge-tts"
            )

        _cfg = config or {}
        voice  = _cfg.get("voice",  self.DEFAULT_VOICE)
        rate   = _cfg.get("rate",   "+0%")
        volume = _cfg.get("volume", "+0%")

        # ── Validate / clean text ────────────────────────────────────
        text = _clean_text(text)
        if not text or _PUNCT_ONLY_RE.match(text):
            logger.warning("Edge TTS: empty/punct-only segment, writing silence", text=repr(text))
            return self._write_silence(output_path, duration=0.4)

        # Minimum length guard — add a period if very short
        if len(text) < 3:
            text = text + "."

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # edge-tts outputs MP3 by default; convert to WAV afterwards
        mp3_path = output_path.replace(".wav", "_tmp_edge.mp3")

        last_exc = None
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                _run_coroutine_in_thread(
                    self._synthesize_async(text, voice, rate, volume, mp3_path)
                )
                break   # success
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    f"Edge TTS attempt {attempt}/{self.MAX_RETRIES} failed: {exc}",
                    text=text[:60]
                )
                if attempt < self.MAX_RETRIES:
                    time.sleep(self.RETRY_DELAY_S)
        else:
            # All retries exhausted — write silence rather than crash the pipeline
            logger.error(
                "Edge TTS: all retries failed, writing silence",
                error=str(last_exc),
                text=text[:60]
            )
            return self._write_silence(output_path, duration=0.5)

        try:
            self._mp3_to_wav(mp3_path, output_path)
        finally:
            if os.path.exists(mp3_path):
                try:
                    os.remove(mp3_path)
                except Exception:
                    pass

        duration = self._measure_duration(output_path)
        logger.info(
            "Edge TTS synthesis completed",
            voice=voice, duration=duration, path=output_path
        )
        return duration

    # ── Async core ──────────────────────────────────────────────────

    async def _synthesize_async(
        self, text: str, voice: str, rate: str, volume: str, output_path: str
    ) -> None:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice, rate=rate, volume=volume)
        await communicate.save(output_path)

    # ── Helpers ─────────────────────────────────────────────────────

    def _mp3_to_wav(self, mp3_path: str, wav_path: str) -> None:
        """Convert MP3 to WAV using ffmpeg (already a dependency in the project)."""
        from audio.processor import run_ffmpeg
        run_ffmpeg([
            "-i", mp3_path,
            "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            wav_path
        ])

    def _write_silence(self, output_path: str, duration: float = 0.4) -> float:
        """Write a short PCM silence WAV file."""
        from audio.processor import run_ffmpeg
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        run_ffmpeg([
            "-f", "lavfi",
            "-i", "anullsrc=r=22050:cl=mono",
            "-t", str(duration),
            "-acodec", "pcm_s16le",
            output_path
        ])
        return duration

    def _measure_duration(self, wav_path: str) -> float:
        """Measure duration from WAV file."""
        if not os.path.exists(wav_path):
            return 0.0
        try:
            with wave.open(wav_path, "rb") as w:
                return w.getnframes() / float(w.getframerate())
        except Exception:
            return 0.0

    def close(self) -> None:
        """No persistent resources to free for edge-tts."""
        logger.debug("EdgeTTS plugin closed (no persistent resources)")
