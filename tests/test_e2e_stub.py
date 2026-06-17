import os
import subprocess
import tempfile
import pytest
from common.models import JobConfig, TimelineMode, TranslationStyle
from cache.manager import CacheManager
from pipeline.model_manager import ModelManager
from pipeline.runner import PipelineRunner
from video.processor import get_video_duration

def create_mock_video(path: str, duration: float = 3.0) -> None:
    """
    Generates a short mock MP4 video file using FFmpeg.
    """
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=blue:s=320x240:r=10:d={duration}",
        "-f", "lavfi", "-i", f"sine=f=440:b=4:d={duration}",
        "-t", str(duration),
        path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to generate mock video via FFmpeg: {result.stderr}")


def test_pipeline_end_to_end():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_video = os.path.join(temp_dir, "input.mp4")
        output_dir = os.path.join(temp_dir, "output")
        cache_dir = os.path.join(temp_dir, "cache")
        
        # 1. Generate a 3-second mock video
        create_mock_video(input_video, 3.0)
        assert os.path.exists(input_video)
        assert abs(get_video_duration(input_video) - 3.0) < 0.05

        # 2. Run Pipeline
        config = JobConfig(
            video_path=input_video,
            output_dir=output_dir,
            timeline_mode=TimelineMode.SEQUENTIAL,
            translation_style=TranslationStyle.NATURAL,
            asr_plugin="stub_asr",
            translator_plugin="stub_translator",
            tts_plugin="stub_tts",
            separator_plugin="stub_separator"
        )
        cache_manager = CacheManager(cache_dir)
        model_manager = ModelManager()
        
        runner = PipelineRunner(
            config=config,
            cache_manager=cache_manager,
            model_manager=model_manager
        )

        output_video = runner.run()

        # 3. Verify output
        assert os.path.exists(output_video)
        # Verify output video duration is extended to 9.4s in Sequential Mode
        out_dur = get_video_duration(output_video)
        assert abs(out_dur - 9.4) < 0.2

        # 4. Verify ModelManager was unloaded
        assert model_manager.get_active_model_id() is None

        # 5. Run a second time to test complete caching cache hits
        runner_cache_test = PipelineRunner(
            config=config,
            cache_manager=cache_manager,
            model_manager=model_manager
        )
        
        # We patch get_video_duration to verify it is NOT called during cached execution,
        # or we check completed stages.
        # Let's count how many times stub plugins are called. In the first run, they generated WAVs.
        # In this second run, they should be entirely skipped due to cache hits.
        import unittest.mock as mock
        with mock.patch("plugins.implementations.stubs.StubASR.transcribe", side_effect=RuntimeError("Should be cached")) as mock_transcribe:
            output_video_cached = runner_cache_test.run()
            assert os.path.exists(output_video_cached)
            # The ASR stage was hit in the cache, so transcribe was not invoked!
            mock_transcribe.assert_not_called()


def test_pipeline_original_sync_mode():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_video = os.path.join(temp_dir, "input.mp4")
        output_dir = os.path.join(temp_dir, "output")
        cache_dir = os.path.join(temp_dir, "cache")
        
        # 1. Generate a 3-second mock video
        create_mock_video(input_video, 3.0)

        # 2. Run Pipeline in ORIGINAL_SYNC mode
        config = JobConfig(
            video_path=input_video,
            output_dir=output_dir,
            timeline_mode=TimelineMode.ORIGINAL_SYNC,
            translation_style=TranslationStyle.NATURAL,
            asr_plugin="stub_asr",
            translator_plugin="stub_translator",
            tts_plugin="stub_tts",
            separator_plugin="stub_separator"
        )
        cache_manager = CacheManager(cache_dir)
        model_manager = ModelManager()
        
        runner = PipelineRunner(
            config=config,
            cache_manager=cache_manager,
            model_manager=model_manager
        )

        output_video = runner.run()

        # 3. Verify output is locked to original duration (3.0s)
        assert os.path.exists(output_video)
        out_dur = get_video_duration(output_video)
        assert abs(out_dur - 3.0) < 0.1

