import os
import sys
import click
import json
import shutil

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from common.models import JobConfig, TimelineMode, TranslationStyle
from common.logging import setup_logging, get_logger
from cache.manager import CacheManager
from pipeline.model_manager import ModelManager
from pipeline.runner import PipelineRunner
from plugins.registry import PluginRegistry, discover_plugins

logger = get_logger("cli.main")

@click.group()
def cli() -> None:
    """DichVideo CLI - Offline video translation and dubbing application."""
    pass

@cli.command()
@click.option("--video", required=True, type=click.Path(exists=True), help="Path to the source foreign language video file.")
@click.option("--output", required=True, type=click.Path(), help="Path to the directory where output files will be written.")
@click.option("--mode", type=click.Choice(["sequential", "original_sync"]), default="sequential", help="Timeline mode: sequential (default) or original_sync.")
@click.option("--style", type=click.Choice(["faithful", "natural", "dub"]), default="faithful", help="Translation style: faithful (default), natural, or dub.")
@click.option("--resume", is_flag=True, default=False, help="Flag to resume from checkpoint if present in output directory.")
@click.option("--cache-dir", type=click.Path(), default=None, help="Directory to store cache files. Defaults to output/.cache")
@click.option("--asr-plugin", default="stub_asr", help="ASR plugin name (default: stub_asr).")
@click.option("--translator-plugin", default="stub_translator", help="Translator plugin name (default: stub_translator).")
@click.option("--tts-plugin", default="stub_tts", help="TTS plugin name (default: stub_tts).")
@click.option("--separator-plugin", default="stub_separator", help="Audio separator plugin name (default: stub_separator).")
@click.option("--subtitle-align", type=int, default=0, help="Subtitle alignment (0: None, 2: Bottom, 6: Top, 10: Middle)")
@click.option("--log-level", default="INFO", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]), help="Logging level.")
def run(
    video: str,
    output: str,
    mode: str,
    style: str,
    resume: bool,
    cache_dir: str,
    asr_plugin: str,
    translator_plugin: str,
    tts_plugin: str,
    separator_plugin: str,
    subtitle_align: int,
    log_level: str
) -> None:
    """
    Executes the translation and dubbing pipeline on the specified input video.
    """
    # 1. Setup logging
    log_file = os.path.join(output, "pipeline.log")
    setup_logging(log_file_path=log_file, level=getattr(click.parser, log_level, 20))
    logger.info("Initializing DichVideo execution pipeline", input_video=video, output_dir=output)

    # 2. Configure Cache
    if not cache_dir:
        cache_dir = os.path.join(output, ".cache")
    cache_manager = CacheManager(cache_dir)

    # 3. Build Config
    config = JobConfig(
        video_path=os.path.abspath(video),
        output_dir=os.path.abspath(output),
        timeline_mode=TimelineMode(mode),
        translation_style=TranslationStyle(style),
        asr_plugin=asr_plugin,
        translator_plugin=translator_plugin,
        tts_plugin=tts_plugin,
        separator_plugin=separator_plugin,
        subtitle_align=subtitle_align
    )

    # 4. Instantiate components
    model_manager = ModelManager()
    runner = PipelineRunner(
        config=config,
        cache_manager=cache_manager,
        model_manager=model_manager
    )

    # Apply resume policy
    if resume:
        logger.info("Checking for existing checkpoint to resume...")
        resumed = runner.load_checkpoint()
        if not resumed:
            logger.info("No valid checkpoint found, starting a fresh run.")

    # 5. Run the pipeline
    try:
        def on_progress(stage: str, progress: float) -> None:
            click.echo(f"[{stage.upper()}] Progress: {progress:.1f}%")

        output_video_path = runner.run(progress_callback=on_progress)
        click.echo(f"\nPipeline successfully completed! Dubbed video: {output_video_path}")
    except Exception as e:
        logger.critical("Pipeline execution crashed", error=str(e))
        click.echo(f"\nPipeline execution failed: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
def list_plugins() -> None:
    """Lists all registered ASR, Separator, Translator, and TTS plugins."""
    discover_plugins("plugins.implementations")
    
    click.echo("--- Available Plugins ---")
    click.echo("\nAudio Separators:")
    for name in PluginRegistry.list_separators():
        plugin = PluginRegistry.get_separator(name)
        click.echo(f"  - {name}: {plugin.get_description()}")
        
    click.echo("\nASR (Transcribers):")
    for name in PluginRegistry.list_asrs():
        plugin = PluginRegistry.get_asr(name)
        click.echo(f"  - {name}: {plugin.get_description()}")
        
    click.echo("\nTranslators:")
    for name in PluginRegistry.list_translators():
        plugin = PluginRegistry.get_translator(name)
        click.echo(f"  - {name}: {plugin.get_description()}")
        
    click.echo("\nTTS (Synthesizers):")
    for name in PluginRegistry.list_tts():
        plugin = PluginRegistry.get_tts(name)
        click.echo(f"  - {name}: {plugin.get_description()}")


@cli.command("download-model")
@click.option("--models-dir", default="models", help="Directory where models should be saved.")
def download_model(models_dir: str) -> None:
    """Download Whisper, Qwen, and Piper models for offline execution."""
    click.echo("Starting model download process...")
    from pipeline.download_manager import ModelDownloadManager
    manager = ModelDownloadManager(base_models_dir=models_dir)
    manager.download_all()
    click.echo("\nAll models downloaded and configured successfully!")


@cli.command("doctor")
@click.option("--models-dir", default="models", help="Directory where models are saved.")
def doctor(models_dir: str) -> None:
    """Diagnose environment health, GPU/CUDA availability, FFmpeg, and model files."""
    click.echo("=== DichVideo Doctor Diagnostics ===")
    
    # 1. Check Python packages
    click.echo("\n1. Checking Python package imports:")
    libs = ['piper', 'faster_whisper', 'demucs', 'llama_cpp', 'huggingface_hub']
    all_libs_ok = True
    for lib in libs:
        try:
            if lib == 'llama_cpp':
                # Pre-load DLL dependencies
                from plugins.implementations.llama_translator import LlamaCppTranslator
            __import__(lib)
            click.echo(f"  [OK] {lib} is installed and importable.")
        except Exception as e:
            click.echo(f"  [ERROR] {lib} failed to import: {e}")
            all_libs_ok = False
            
    # 2. Check FFmpeg / FFprobe
    click.echo("\n2. Checking FFmpeg/FFprobe installation:")
    ffmpeg_ok = True
    for cmd in ["ffmpeg", "ffprobe"]:
        try:
            import subprocess
            res = subprocess.run([cmd, "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode == 0:
                first_line = res.stdout.split('\n')[0]
                click.echo(f"  [OK] {cmd} is available in PATH: {first_line}")
            else:
                click.echo(f"  [ERROR] {cmd} returned error code {res.returncode}")
                ffmpeg_ok = False
        except Exception as e:
            click.echo(f"  [ERROR] {cmd} is NOT available in PATH: {e}")
            ffmpeg_ok = False
            
    # 3. Check GPU/CUDA availability
    click.echo("\n3. Checking GPU/CUDA status:")
    import sys
    # Check PyTorch cuda
    torch_cuda = False
    try:
        import torch
        torch_cuda = torch.cuda.is_available()
        click.echo(f"  [INFO] PyTorch CUDA available: {torch_cuda} (Version: {torch.__version__})")
        if torch_cuda:
            click.echo(f"  [INFO] PyTorch GPU Device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        click.echo("  [WARNING] PyTorch is not installed.")
        
    # Check ctranslate2 cuda
    ct_cuda = False
    try:
        import ctranslate2
        try:
            ct_cuda = len(ctranslate2.get_supported_compute_types("cuda")) > 0
        except Exception:
            ct_cuda = False
        click.echo(f"  [INFO] ctranslate2 CUDA device support check: {ct_cuda}")
    except ImportError:
        pass
        
    if not torch_cuda and not ct_cuda:
        click.echo("  [WARNING] CUDA is not available for all frameworks. Speech transcription and voice separation will run on CPU.")
    else:
        click.echo("  [OK] CUDA hardware acceleration is supported for running models.")
        
    # 4. Check model files existence
    click.echo("\n4. Checking model files in local storage:")
    models_dir = os.path.abspath(models_dir)
    whisper_path = os.path.join(models_dir, "whisper-tiny")
    translator_path = os.path.join(models_dir, "translator", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
    tts_onnx = os.path.join(models_dir, "tts", "vi_VN-vivos-x_low.onnx")
    tts_json = os.path.join(models_dir, "tts", "vi_VN-vivos-x_low.onnx.json")
    
    models_ok = True
    # Check Whisper
    if os.path.exists(whisper_path) and os.path.isdir(whisper_path):
        click.echo(f"  [OK] Whisper tiny folder exists: {whisper_path}")
    else:
        click.echo(f"  [MISSING] Whisper tiny folder not found at: {whisper_path}")
        models_ok = False
        
    # Check Translator
    if os.path.exists(translator_path):
        click.echo(f"  [OK] Translator GGUF model exists: {translator_path}")
    else:
        click.echo(f"  [MISSING] Translator GGUF model not found at: {translator_path}")
        models_ok = False
        
    # Check TTS ONNX
    if os.path.exists(tts_onnx) and os.path.exists(tts_json):
        click.echo(f"  [OK] Piper TTS model/config exists: {tts_onnx}")
    else:
        click.echo(f"  [MISSING] Piper TTS model/config not found at: {tts_onnx}")
        models_ok = False

    click.echo("\n=== Summary ===")
    if all_libs_ok and ffmpeg_ok and models_ok:
        click.echo("Doctor Report: HEALTHY. All system requirements, plugins, and model files are present.")
    else:
        click.echo("Doctor Report: UNHEALTHY. Please download missing models or install system dependencies.")
        sys.exit(1)


def generate_benchmark_wav(path: str, duration: float = 5.0) -> None:
    import wave
    import math
    import struct
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        n_frames = int(16000 * duration)
        for i in range(n_frames):
            val = int(30000.0 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0))
            data = struct.pack('<h', val)
            w.writeframes(data)


@cli.command("benchmark-asr")
@click.option("--models-dir", default="models", help="Directory where models are saved.")
@click.option("--device", default="cpu", type=click.Choice(["cpu", "cuda"]), help="Device to execute model on.")
def benchmark_asr(models_dir: str, device: str) -> None:
    """Benchmark speech recognition transcription speed and RTF."""
    discover_plugins("plugins.implementations")
    click.echo(f"Benchmarking Whisper ASR on device: {device}")
    
    model_path = os.path.abspath(os.path.join(models_dir, "whisper-tiny"))
    if not os.path.exists(model_path):
        click.echo(f"ASR Model not found at {model_path}. Run download-model first.")
        sys.exit(1)
        
    temp_wav = os.path.abspath(os.path.join(models_dir, "temp_benchmark_asr.wav"))
    generate_benchmark_wav(temp_wav, 5.0)
    
    try:
        import time
        asr_cls = PluginRegistry.get_asr("faster_whisper")
        asr = asr_cls()
        
        click.echo("Loading model...")
        t0 = time.perf_counter()
        # Test lazy load/transcribe
        t1 = time.perf_counter()
        click.echo("Transcribing 5.0s audio clip...")
        t2 = time.perf_counter()
        segments = asr.transcribe(audio_path=temp_wav, language="en", model_path=model_path, device=device)
        t3 = time.perf_counter()
        
        load_time = (t1 - t0) * 1000
        trans_time = t3 - t2
        rtf = trans_time / 5.0
        
        click.echo("\n--- ASR Benchmark Results ---")
        click.echo(f"  Model load time: {load_time:.2f} ms")
        click.echo(f"  Transcription time: {trans_time:.2f} s")
        click.echo(f"  Real Time Factor (RTF): {rtf:.3f}")
        click.echo(f"  Segments transcribed: {len(segments)}")
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)


@cli.command("benchmark-tts")
@click.option("--models-dir", default="models", help="Directory where models are saved.")
def benchmark_tts(models_dir: str) -> None:
    """Benchmark Piper TTS Vietnamese voice synthesis speed."""
    discover_plugins("plugins.implementations")
    click.echo("Benchmarking Piper TTS...")
    
    model_path = os.path.abspath(os.path.join(models_dir, "tts", "vi_VN-vivos-x_low.onnx"))
    if not os.path.exists(model_path):
        click.echo(f"TTS Model not found at {model_path}. Run download-model first.")
        sys.exit(1)
        
    temp_wav = os.path.abspath(os.path.join(models_dir, "temp_benchmark_tts.wav"))
    text = "Xin chào, đây là kiểm tra hiệu năng tổng hợp tiếng Việt ngoại tuyến."
    
    try:
        import time
        tts_cls = PluginRegistry.get_tts("piper")
        tts = tts_cls()
        
        click.echo("Synthesizing test text...")
        t0 = time.perf_counter()
        audio_dur = tts.synthesize(
            text=text,
            output_path=temp_wav,
            model_path=model_path,
            config={"use_cuda": False}
        )
        elapsed = time.perf_counter() - t0
        rtf = elapsed / audio_dur if audio_dur > 0 else 0.0
        chars_per_sec = len(text) / elapsed if elapsed > 0 else 0.0
        
        click.echo("\n--- TTS Benchmark Results ---")
        click.echo(f"  Text synthesized: \"{text}\"")
        click.echo(f"  Synthesis elapsed time: {elapsed:.2f} s")
        click.echo(f"  Generated audio duration: {audio_dur:.2f} s")
        click.echo(f"  Real Time Factor (RTF): {rtf:.3f}")
        click.echo(f"  Throughput speed: {chars_per_sec:.2f} chars/sec")
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)


@cli.command("benchmark-translator")
@click.option("--models-dir", default="models", help="Directory where models are saved.")
@click.option("--style", default="natural", type=click.Choice(["faithful", "natural", "dub"]), help="Translation style.")
def benchmark_translator(models_dir: str, style: str) -> None:
    """Benchmark llama.cpp translation speed."""
    discover_plugins("plugins.implementations")
    click.echo(f"Benchmarking LlamaCpp GGUF translation style: {style}")
    
    model_path = os.path.abspath(os.path.join(models_dir, "translator", "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    if not os.path.exists(model_path):
        click.echo(f"Translator Model GGUF not found at {model_path}. Run download-model first.")
        sys.exit(1)
        
    from common.models import SubtitleSegment
    test_segments = [
        SubtitleSegment(index=1, start=0.0, end=3.0, text="Hello and welcome to this video tutorial."),
        SubtitleSegment(index=2, start=3.2, end=6.5, text="Today, we are going to learn how to translate and dub videos using Python."),
        SubtitleSegment(index=3, start=7.0, end=10.0, text="This process is fully automated and offline.")
    ]
    
    import time
    t_cls = PluginRegistry.get_translator("llama_cpp")
    translator = t_cls()
    
    click.echo("Translating subtitle batch (3 segments)...")
    t0 = time.perf_counter()
    results = translator.translate(test_segments, TranslationStyle(style), model_path=model_path)
    elapsed = time.perf_counter() - t0
    
    click.echo("\n--- Translator Benchmark Results ---")
    click.echo(f"  Translation elapsed time: {elapsed:.2f} s")
    click.echo(f"  Segments processed: {len(results)}")
    for r in results:
        click.echo(f"    Seg {r.index} | EN: {r.text}")
        click.echo(f"           | VN: {r.translated_text}")


@cli.command("benchmark-separator")
@click.option("--models-dir", default="models", help="Directory where models are saved.")
@click.option("--device", default="cpu", type=click.Choice(["cpu", "cuda"]), help="Device to execute model on.")
def benchmark_separator(models_dir: str, device: str) -> None:
    """Benchmark audio separation using Demucs."""
    discover_plugins("plugins.implementations")
    click.echo(f"Benchmarking Demucs Separator on device: {device}")
    
    temp_wav = os.path.abspath(os.path.join(models_dir, "temp_benchmark_sep.wav"))
    generate_benchmark_wav(temp_wav, 5.0)
    
    out_dir = os.path.abspath(os.path.join(models_dir, "temp_benchmark_sep_out"))
    os.makedirs(out_dir, exist_ok=True)
    
    try:
        import time
        sep_cls = PluginRegistry.get_separator("demucs")
        separator = sep_cls()
        
        click.echo("Executing Demucs audio separation...")
        t0 = time.perf_counter()
        stems = separator.separate(audio_path=temp_wav, output_dir=out_dir, device=device)
        elapsed = time.perf_counter() - t0
        rtf = elapsed / 5.0
        
        click.echo("\n--- Separator Benchmark Results ---")
        click.echo(f"  Separation elapsed time: {elapsed:.2f} s")
        click.echo(f"  Real Time Factor (RTF): {rtf:.3f}")
        click.echo(f"  Vocals path: {stems.get('vocals')}")
        click.echo(f"  Background path: {stems.get('background')}")
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        if os.path.exists(out_dir):
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)


@cli.command("validate-video")
@click.argument("video-path", type=click.Path(exists=True))
@click.option("--models-dir", default="models", help="Directory where models are saved.")
@click.option("--mode", type=click.Choice(["sequential", "original_sync"]), default="sequential", help="Timeline mode.")
@click.option("--style", type=click.Choice(["faithful", "natural", "dub"]), default="faithful", help="Translation style.")
@click.option("--subtitle-align", type=int, default=0, help="Subtitle alignment (0: None, 2: Bottom, 6: Top, 10: Middle)")
def validate_video(video_path: str, models_dir: str, mode: str, style: str, subtitle_align: int) -> None:
    """Run E2E MVP pipeline using real models, output dubbed_video.mp4 and validation_report.json."""
    import time
    from video.processor import get_video_duration
    
    t_start = time.perf_counter()
    click.echo(f"Starting E2E Validation on video: {video_path}")
    
    models_dir = os.path.abspath(models_dir)
    whisper_path = os.path.join(models_dir, "whisper-tiny")
    translator_path = os.path.join(models_dir, "translator", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
    tts_path = os.path.join(models_dir, "tts", "vi_VN-vivos-x_low.onnx")
    
    if not (os.path.exists(whisper_path) and os.path.exists(translator_path) and os.path.exists(tts_path)):
        click.echo("Error: Models are missing. Please run download-model first.")
        sys.exit(1)
        
    output_dir = os.path.abspath("cli_out")
    os.makedirs(output_dir, exist_ok=True)
    
    config = JobConfig(
        video_path=os.path.abspath(video_path),
        output_dir=output_dir,
        timeline_mode=TimelineMode(mode),
        translation_style=TranslationStyle(style),
        asr_plugin="faster_whisper",
        translator_plugin="llama_cpp",
        tts_plugin="piper",
        separator_plugin="demucs",
        model_paths={
            "asr": whisper_path,
            "translator": translator_path,
            "tts": tts_path
        },
        subtitle_align=subtitle_align
    )
    
    cache_manager = CacheManager(os.path.join(output_dir, ".cache"))
    model_manager = ModelManager()
    
    runner = PipelineRunner(
        config=config,
        cache_manager=cache_manager,
        model_manager=model_manager
    )
    
    stage_durations = {}
    last_stage_time = time.perf_counter()
    
    def on_progress(stage: str, progress: float) -> None:
        nonlocal last_stage_time
        now = time.perf_counter()
        stage_durations[stage] = now - last_stage_time
        last_stage_time = now
        click.echo(f"[VAL-STAGE: {stage.upper()}] Progress: {progress:.1f}%")
        
    try:
        output_temp_video = runner.run(progress_callback=on_progress)
        
        final_video_path = os.path.abspath("dubbed_video.mp4")
        shutil.copy2(output_temp_video, final_video_path)
        click.echo(f"Dubbed video successfully copied to: {final_video_path}")
        
        # Retrieve segments from runner state
        segments = runner.state.get("stage_data", {}).get("translation", {}).get("translated_segments", [])
        
        t_end = time.perf_counter()
        total_time = t_end - t_start
        
        report = {
            "success": True,
            "input_video": os.path.abspath(video_path),
            "input_duration": runner.state.get("video_duration", 0.0),
            "output_video": final_video_path,
            "output_duration": get_video_duration(final_video_path),
            "total_elapsed_seconds": total_time,
            "stage_durations_seconds": stage_durations,
            "segment_count": len(segments),
            "translations": [
                {
                    "index": s.get("index") if isinstance(s, dict) else s.index,
                    "english": s.get("text") if isinstance(s, dict) else s.text,
                    "vietnamese": s.get("translated_text") if isinstance(s, dict) else s.translated_text
                }
                for s in segments
            ]
        }
        
        report_path = os.path.abspath("validation_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            
        click.echo(f"Validation report saved to: {report_path}")
        
    except Exception as e:
        logger.exception("Validation run failed")
        click.echo(f"Validation run failed: {str(e)}", err=True)
        report = {
            "success": False,
            "error": str(e),
            "total_elapsed_seconds": time.perf_counter() - t_start
        }
        with open("validation_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        sys.exit(1)


if __name__ == "__main__":
    cli()
