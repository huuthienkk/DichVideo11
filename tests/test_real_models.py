import sys
import os
import unittest.mock as mock

# 1. Mock external heavy libraries to prevent DLL loading issues (like llama.dll) on test environments
mock_llama_cpp = mock.MagicMock()
sys.modules["llama_cpp"] = mock_llama_cpp

mock_faster_whisper = mock.MagicMock()
sys.modules["faster_whisper"] = mock_faster_whisper

mock_piper = mock.MagicMock()
sys.modules["piper"] = mock_piper

import pytest
from common.models import SubtitleSegment, TranslationStyle
from plugins.registry import PluginRegistry, discover_plugins


def test_real_plugins_registered():
    discover_plugins("plugins.implementations")
    assert "demucs" in PluginRegistry.list_separators()
    assert "faster_whisper" in PluginRegistry.list_asrs()
    assert "llama_cpp" in PluginRegistry.list_translators()
    assert "piper" in PluginRegistry.list_tts()


def test_demucs_wrapper_execution():
    discover_plugins("plugins.implementations")
    separator_cls = PluginRegistry.get_separator("demucs")
    separator = separator_cls()

    # Mock subprocess.run to verify it executes the demucs CLI command correctly
    with mock.patch("subprocess.run") as mock_run, \
         mock.patch("os.walk") as mock_walk:
        
        # Mock os.walk to find our simulated output wav files
        mock_walk.return_value = [
            ("/out/htdemucs/input", [], ["vocals.wav", "no_vocals.wav"])
        ]
        
        # Configure mock_run return code
        mock_run.return_value.returncode = 0
        
        res = separator.separate(
            audio_path="/in/audio.wav",
            output_dir="/out",
            model_path="htdemucs_mira",
            device="cuda"
        )
        
        # Verify subprocess command
        mock_run.assert_called_once()
        called_args = mock_run.call_args[0][0]
        
        assert "demucs" in called_args or "demucs.separate" in "".join(called_args)
        assert "--two-stems" in called_args
        assert "-d" in called_args
        assert "cuda" in called_args
        assert "-n" in called_args
        assert "htdemucs_mira" in called_args
        
        # Normalize paths for platform independence
        assert os.path.normpath(res["vocals"]) == os.path.normpath("/out/htdemucs/input/vocals.wav")
        assert os.path.normpath(res["background"]) == os.path.normpath("/out/htdemucs/input/no_vocals.wav")


def test_whisper_wrapper_inference():
    discover_plugins("plugins.implementations")
    asr_cls = PluginRegistry.get_asr("faster_whisper")
    asr = asr_cls()

    # Configure our module mock
    mock_model = mock.MagicMock()
    mock_faster_whisper.WhisperModel = mock_model
    
    # Mock segment returned by Whisper
    mock_seg = mock.MagicMock()
    mock_seg.start = 1.0
    mock_seg.end = 2.5
    mock_seg.text = "Hello world"
    
    mock_info = mock.MagicMock()
    mock_info.language = "en"
    
    mock_model_instance = mock_model.return_value
    mock_model_instance.transcribe.return_value = ([mock_seg], mock_info)

    segments = asr.transcribe(
        audio_path="/path/vocals.wav",
        language="en",
        model_path="small",
        device="cpu"
    )
    
    # Verify model was initialized and run
    mock_model.assert_called_once_with("small", device="cpu", compute_type="int8")
    mock_model_instance.transcribe.assert_called_once_with("/path/vocals.wav", language="en", beam_size=5)
    
    assert len(segments) == 1
    assert segments[0].index == 1
    assert segments[0].start == 1.0
    assert segments[0].end == 2.5
    assert segments[0].text == "Hello world"


def test_llama_translator_inference():
    discover_plugins("plugins.implementations")
    translator_cls = PluginRegistry.get_translator("llama_cpp")
    translator = translator_cls()

    # Configure our module mock
    mock_model = mock.MagicMock()
    mock_llama_cpp.Llama = mock_model
    
    mock_response = {
        "choices": [
            {
                "message": {
                    "content": "LINE 1: Xin chào thế giới"
                }
            }
        ]
    }
    mock_model_instance = mock_model.return_value
    mock_model_instance.create_chat_completion.return_value = mock_response

    input_segments = [
        SubtitleSegment(index=1, start=0.0, end=2.0, text="Hello world")
    ]
    
    translated = translator.translate(
        segments=input_segments,
        style=TranslationStyle.NATURAL,
        model_path="/models/translation.gguf",
        config={"n_ctx": 1024, "n_gpu_layers": 32}
    )
    
    # Verify model initialization
    mock_model.assert_called_once_with(
        model_path="/models/translation.gguf",
        n_ctx=1024,
        n_gpu_layers=32,
        verbose=False
    )
    # Verify chat completion called
    mock_model_instance.create_chat_completion.assert_called_once()
    
    assert len(translated) == 1
    assert translated[0].translated_text == "Xin chào thế giới"


def test_piper_tts_synthesis():
    discover_plugins("plugins.implementations")
    tts_cls = PluginRegistry.get_tts("piper")
    tts = tts_cls()

    # Configure our module mock
    mock_voice = mock.MagicMock()
    mock_piper.PiperVoice = mock_voice
    mock_piper.SynthesisConfig = mock.MagicMock
    
    # Mock voice synthesis AudioChunk generator
    mock_chunk = mock.MagicMock()
    mock_chunk.sample_rate = 22050
    mock_chunk.sample_width = 2
    mock_chunk.sample_channels = 1
    mock_chunk.audio_int16_bytes = b"\x00" * 44100  # 1 second of silence
    
    mock_voice_instance = mock_voice.load.return_value
    mock_voice_instance.synthesize.return_value = [mock_chunk]

    # Mock wave module to avoid disk writes
    mock_wave_file = mock.MagicMock()

    with mock.patch("wave.open", return_value=mock_wave_file) as mock_wave_open, \
         mock.patch("os.path.exists", return_value=True):
        
        # Mock wave file getnframes and getframerate for duration calculation
        # 22050 frames at 22050Hz = 1.0s
        mock_wave_file.__enter__.return_value = mock_wave_file
        mock_wave_file.getnframes.return_value = 22050
        mock_wave_file.getframerate.return_value = 22050

        duration = tts.synthesize(
            text="Xin chào",
            output_path="/out/tts.wav",
            speaker_id="3",
            model_path="/models/vietnamese.onnx",
            config={"use_cuda": True}
        )
        
        # Verify voice load and synthesize calls
        mock_voice.load.assert_called_once_with(
            model_path="/models/vietnamese.onnx",
            config_path="/models/vietnamese.onnx.json",
            use_cuda=True
        )
        mock_voice_instance.synthesize.assert_called_once()
        
        assert duration == 1.0
