import os
import subprocess
import shutil
from typing import List, Optional
from common.models import TimelineSegment
from common.logging import get_logger

logger = get_logger("audio.processor")

_ffmpeg_cached_path = None
_ffprobe_cached_path = None

def get_ffmpeg_path() -> str:
    """
    Finds the FFmpeg executable dynamically, with fallbacks for Windows.
    """
    global _ffmpeg_cached_path
    if _ffmpeg_cached_path:
        return _ffmpeg_cached_path

    # 1. Standard search in system PATH
    path = shutil.which("ffmpeg")
    if path:
        _ffmpeg_cached_path = path
        return path

    # 2. Try running 'where.exe' to resolve it in case PATH changed but wasn't refreshed in parent process
    try:
        res = subprocess.run(["where.exe", "ffmpeg"], capture_output=True, text=True, check=True)
        paths = [p.strip() for p in res.stdout.splitlines() if p.strip()]
        if paths and os.path.exists(paths[0]):
            _ffmpeg_cached_path = paths[0]
            return paths[0]
    except Exception:
        pass

    # 3. Check common winget package location on Windows
    try:
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if local_app_data:
            winget_packages = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
            if os.path.exists(winget_packages):
                for root, dirs, files in os.walk(winget_packages):
                    if "ffmpeg.exe" in files:
                        full_path = os.path.join(root, "ffmpeg.exe")
                        _ffmpeg_cached_path = full_path
                        return full_path
    except Exception:
        pass

    # Fallback to default
    return "ffmpeg"


def get_ffprobe_path() -> str:
    """
    Finds the FFprobe executable dynamically, with fallbacks for Windows.
    """
    global _ffprobe_cached_path
    if _ffprobe_cached_path:
        return _ffprobe_cached_path

    # 1. Standard search in system PATH
    path = shutil.which("ffprobe")
    if path:
        _ffprobe_cached_path = path
        return path

    # 2. Try running 'where.exe'
    try:
        res = subprocess.run(["where.exe", "ffprobe"], capture_output=True, text=True, check=True)
        paths = [p.strip() for p in res.stdout.splitlines() if p.strip()]
        if paths and os.path.exists(paths[0]):
            _ffprobe_cached_path = paths[0]
            return paths[0]
    except Exception:
        pass

    # 3. Check common winget package location on Windows
    try:
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if local_app_data:
            winget_packages = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
            if os.path.exists(winget_packages):
                for root, dirs, files in os.walk(winget_packages):
                    if "ffprobe.exe" in files:
                        full_path = os.path.join(root, "ffprobe.exe")
                        _ffprobe_cached_path = full_path
                        return full_path
    except Exception:
        pass

    # Fallback to default
    return "ffprobe"


def run_ffmpeg(args: List[str]) -> str:
    """
    Executes FFmpeg with the given arguments. Returns stdout as string.
    Raises RuntimeError if execution fails.
    """
    ffmpeg_exe = get_ffmpeg_path()
    cmd = [ffmpeg_exe, "-y"] + args
    logger.debug("Running FFmpeg command", cmd=" ".join(cmd))
    
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        logger.error("FFmpeg execution failed", error=e.stderr, cmd=" ".join(cmd))
        raise RuntimeError(f"FFmpeg error: {e.stderr}") from e
    except FileNotFoundError as e:
        logger.critical(f"FFmpeg executable '{ffmpeg_exe}' not found. Please ensure FFmpeg is installed and in PATH.")
        raise RuntimeError(f"FFmpeg executable '{ffmpeg_exe}' not found in system PATH.") from e


def build_atempo_filter(speed_factor: float) -> str:
    """
    Builds an atempo filter chain for the given speed factor.
    
    FFmpeg's atempo filter is limited to the range [0.5, 2.0].
    For speed factors outside this range, we chain multiple atempo filters.
    
    Examples:
        speed=1.5  → "atempo=1.5"
        speed=2.5  → "atempo=2.0,atempo=1.25"
        speed=3.0  → "atempo=2.0,atempo=1.5"
        speed=4.0  → "atempo=2.0,atempo=2.0"
        speed=0.4  → "atempo=0.5,atempo=0.8"
    """
    filters = []
    remaining = speed_factor

    if remaining > 1.0:
        # Chain atempo=2.0 until remaining is within [1.0, 2.0]
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        filters.append(f"atempo={remaining:.6f}")
    elif remaining < 1.0:
        # Chain atempo=0.5 until remaining is within [0.5, 1.0]
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        filters.append(f"atempo={remaining:.6f}")
    else:
        # Exactly 1.0, no filter needed (handled by caller)
        filters.append("atempo=1.0")

    return ",".join(filters)


def change_audio_speed(input_path: str, output_path: str, speed_factor: float) -> None:
    """
    Changes the speed of an audio file using the FFmpeg atempo filter.
    Supports speed factors > 2.0 via cascaded atempo filters.
    """
    if abs(speed_factor - 1.0) < 0.01:
        # Just copy if speed is approximately 1.0
        try:
            import shutil
            shutil.copy2(input_path, output_path)
            return
        except Exception as e:
            logger.warning("Failed to copy file directly, falling back to FFmpeg copy", error=str(e))
            run_ffmpeg(["-i", input_path, "-acodec", "pcm_s16le", output_path])
            return

    atempo_chain = build_atempo_filter(speed_factor)
    args = [
        "-i", input_path,
        "-filter:a", atempo_chain,
        "-acodec", "pcm_s16le",
        output_path
    ]
    run_ffmpeg(args)


def mix_audio(
    bg_audio_path: Optional[str],
    segments: List[TimelineSegment],
    output_path: str
) -> None:
    """
    Delays and mixes multiple TTS audio segments with the background audio track using FFmpeg.
    To avoid Windows command line character limits (8,191 chars) with many segments,
    segments are mixed in batches of 25.
    """
    if not segments:
        if bg_audio_path and os.path.exists(bg_audio_path):
            run_ffmpeg(["-i", bg_audio_path, "-acodec", "pcm_s16le", output_path])
        else:
            # Create a 5-second silence if nothing is there
            run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "5", output_path])
        return

    BATCH_SIZE = 25
    current_bg = bg_audio_path
    temp_dir = os.path.dirname(os.path.abspath(output_path))
    temp_files = []

    try:
        # Process segments in chunks of BATCH_SIZE
        for batch_idx in range(0, len(segments), BATCH_SIZE):
            batch_segs = segments[batch_idx : batch_idx + BATCH_SIZE]
            
            # If this is the last batch, output directly to the final destination
            if batch_idx + BATCH_SIZE < len(segments):
                batch_out = os.path.join(temp_dir, f"mix_batch_{batch_idx}.wav")
                temp_files.append(batch_out)
            else:
                batch_out = output_path

            args = []
            input_index = 0

            if current_bg and os.path.exists(current_bg):
                args += ["-i", current_bg]
                bg_index = 0
                input_index += 1
            else:
                bg_index = None

            for seg in batch_segs:
                args += ["-i", seg.audio_path]

            filter_parts = []
            mix_inputs = []

            if bg_index is not None:
                mix_inputs.append("[0:a]")

            for idx, seg in enumerate(batch_segs):
                f_idx = idx + input_index
                delay_ms = int(seg.start * 1000)

                speed_filter = ""
                if abs(seg.speed_factor - 1.0) >= 0.01:
                    atempo_chain = build_atempo_filter(seg.speed_factor)
                    speed_filter = f"{atempo_chain},"

                delayed_label = f"[delayed_{idx}]"
                filter_parts.append(
                    f"[{f_idx}:a]{speed_filter}adelay={delay_ms}|{delay_ms}{delayed_label}"
                )
                mix_inputs.append(delayed_label)

            inputs_count = len(mix_inputs)
            filter_parts.append(
                f"{''.join(mix_inputs)}amix=inputs={inputs_count}:duration=longest:normalize=0[mixed_out]"
            )

            filter_complex_str = ";".join(filter_parts)

            args += [
                "-filter_complex", filter_complex_str,
                "-map", "[mixed_out]",
                "-acodec", "pcm_s16le",
                batch_out
            ]

            run_ffmpeg(args)

            # Use the output of this batch as the background input for the next batch
            current_bg = batch_out

    finally:
        # Clean up all intermediate batch WAV files
        for tf in temp_files:
            if os.path.exists(tf) and tf != output_path:
                try:
                    os.remove(tf)
                except Exception as e:
                    logger.warning(f"Failed to clean up intermediate batch file {tf}: {e}")
