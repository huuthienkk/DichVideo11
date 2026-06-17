import json
import os
import shutil
import tempfile
import pytest
from common.models import JobConfig, SubtitleSegment, TimelineMode
from cache.manager import CacheManager
from pipeline.model_manager import ModelManager
from pipeline.runner import PipelineRunner
from plugins.implementations.stubs import write_dummy_wav


def test_checkpoint_save_and_load():
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "output")
        os.makedirs(output_dir, exist_ok=True)
        
        # Create a dummy video file
        dummy_video = os.path.join(temp_dir, "video.mp4")
        write_dummy_wav(dummy_video, 5.0)

        config = JobConfig(video_path=dummy_video, output_dir=output_dir)
        cache_manager = CacheManager(os.path.join(temp_dir, "cache"))
        model_manager = ModelManager()

        runner = PipelineRunner(config, cache_manager, model_manager)
        
        # Modify runner state manually and save checkpoint
        runner.state["completed_stages"] = ["audio_extraction", "voice_separation"]
        runner.state["stage_data"] = {"audio_extraction": {"key": "val"}}
        runner.state["video_duration"] = 5.0
        runner.save_checkpoint()

        assert os.path.exists(runner.checkpoint_path)

        # Create new runner and load checkpoint
        new_runner = PipelineRunner(config, cache_manager, model_manager)
        resumed = new_runner.load_checkpoint()

        assert resumed is True
        assert "audio_extraction" in new_runner.state["completed_stages"]
        assert "voice_separation" in new_runner.state["completed_stages"]
        assert "asr" not in new_runner.state["completed_stages"]
        assert new_runner.state["stage_data"]["audio_extraction"]["key"] == "val"
        assert new_runner.state["video_duration"] == 5.0


def test_checkpoint_resumption_skips_completed_stages(monkeypatch):
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "output")
        os.makedirs(output_dir, exist_ok=True)
        
        dummy_video = os.path.join(temp_dir, "video.mp4")
        write_dummy_wav(dummy_video, 5.0)

        config = JobConfig(video_path=dummy_video, output_dir=output_dir)
        cache_manager = CacheManager(os.path.join(temp_dir, "cache"))
        model_manager = ModelManager()

        runner = PipelineRunner(config, cache_manager, model_manager)
        
        # Mock the individual stage runners to track executions
        calls = []
        
        monkeypatch.setattr(runner, "_stage_audio_extraction", lambda: calls.append("audio_extraction"))
        monkeypatch.setattr(runner, "_stage_voice_separation", lambda: calls.append("voice_separation"))
        monkeypatch.setattr(runner, "_stage_asr", lambda: calls.append("asr"))
        monkeypatch.setattr(runner, "_stage_translation", lambda: calls.append("translation"))
        monkeypatch.setattr(runner, "_stage_tts", lambda: calls.append("tts"))
        monkeypatch.setattr(runner, "_stage_timeline_build", lambda: calls.append("timeline_build"))
        monkeypatch.setattr(runner, "_stage_audio_mixing", lambda: calls.append("audio_mixing"))
        
        # Mock final render to set output video and save calls
        def mock_render():
            calls.append("render")
            runner.state["stage_data"]["render"] = {"output_video": os.path.join(output_dir, "final.mp4")}
        monkeypatch.setattr(runner, "_stage_render", mock_render)

        # 1. First run, manually simulate checkpoint with some stages done
        runner.state["completed_stages"] = ["audio_extraction", "voice_separation"]
        runner.state["video_duration"] = 5.0
        runner.save_checkpoint()

        # Execute pipeline
        output_file = runner.run()

        # Verify that stages in checkpoint were skipped, but others executed
        assert "audio_extraction" not in calls
        assert "voice_separation" not in calls
        assert "asr" in calls
        assert "render" in calls
        assert output_file == os.path.join(output_dir, "final.mp4")
