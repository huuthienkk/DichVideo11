import os
import shutil
import tempfile
import pytest
from common.models import SubtitleSegment, TranslationStyle
from plugins.registry import PluginRegistry, discover_plugins


def test_plugin_discovery_and_registration():
    # Discover plugins
    discover_plugins("plugins.implementations")

    # Verify stubs are registered
    assert "stub_separator" in PluginRegistry.list_separators()
    assert "stub_asr" in PluginRegistry.list_asrs()
    assert "stub_translator" in PluginRegistry.list_translators()
    assert "stub_tts" in PluginRegistry.list_tts()


def test_stub_separator():
    discover_plugins("plugins.implementations")
    separator_cls = PluginRegistry.get_separator("stub_separator")
    separator = separator_cls()

    with tempfile.TemporaryDirectory() as temp_dir:
        dummy_audio = os.path.join(temp_dir, "input.wav")
        # Just create a path string, the stub will generate output WAVs
        stems = separator.separate(dummy_audio, temp_dir)
        
        assert "vocals" in stems
        assert "background" in stems
        assert os.path.exists(stems["vocals"])
        assert os.path.exists(stems["background"])


def test_stub_asr():
    discover_plugins("plugins.implementations")
    asr_cls = PluginRegistry.get_asr("stub_asr")
    asr = asr_cls()

    segments = asr.transcribe("dummy_path.wav", "en")
    assert len(segments) == 3
    assert segments[0].text == "Hello world"
    assert segments[0].start == 0.0
    assert segments[0].end == 2.0


def test_stub_translator():
    discover_plugins("plugins.implementations")
    translator_cls = PluginRegistry.get_translator("stub_translator")
    translator = translator_cls()

    inputs = [
        SubtitleSegment(index=1, start=0.0, end=2.0, text="Hello world"),
    ]
    outputs = translator.translate(inputs, TranslationStyle.NATURAL)
    
    assert len(outputs) == 1
    assert outputs[0].translated_text == "Hello world [VN-natural]"


def test_stub_tts():
    discover_plugins("plugins.implementations")
    tts_cls = PluginRegistry.get_tts("stub_tts")
    tts = tts_cls()

    with tempfile.TemporaryDirectory() as temp_dir:
        output_wav = os.path.join(temp_dir, "tts.wav")
        duration = tts.synthesize("Hello", output_wav)
        
        assert duration > 0
        assert os.path.exists(output_wav)
