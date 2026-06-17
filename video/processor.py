import re
import subprocess
from typing import List
from common.logging import get_logger
from audio.processor import run_ffmpeg, get_ffmpeg_path, get_ffprobe_path

logger = get_logger("video.processor")

def get_video_duration(video_path: str) -> float:
    """
    Retrieves the duration of a video file in seconds.
    Tries ffprobe first, then falls back to parsing ffmpeg stderr.
    """
    # 1. Try FFprobe
    ffprobe_exe = get_ffprobe_path()
    ffprobe_cmd = [
        ffprobe_exe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    try:
        result = subprocess.run(
            ffprobe_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
        duration_str = result.stdout.strip()
        if duration_str:
            return float(duration_str)
    except Exception as e:
        logger.debug("FFprobe duration detection failed, falling back to FFmpeg parser", error=str(e))

    # 2. Fallback to FFmpeg stderr parser
    ffmpeg_exe = get_ffmpeg_path()
    ffmpeg_cmd = [ffmpeg_exe, "-i", video_path]
    try:
        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        # Parse Duration: 00:01:23.45 from stderr
        match = re.search(r"Duration:\s+(\d+):(\d+):(\d+\.\d+)", result.stderr)
        if match:
            hours = int(match.group(1))
            minutes = int(match.group(2))
            seconds = float(match.group(3))
            return hours * 3600 + minutes * 60 + seconds
    except Exception as e:
        logger.error("Failed to parse video duration with FFmpeg fallback", error=str(e))

    raise RuntimeError(f"Could not retrieve video duration for: {video_path}")


def extract_audio(video_path: str, output_audio_path: str) -> None:
    """
    Extracts the audio track from a video file and saves it.
    """
    logger.info("Extracting audio from video", video_path=video_path, output=output_audio_path)
    args = [
        "-i", video_path,
        "-vn",                 # Disable video recording
        "-acodec", "pcm_s16le", # Output uncompressed 16-bit WAV
        "-ar", "44100",         # Standard sample rate
        "-ac", "2",             # Force stereo
        output_audio_path
    ]
    run_ffmpeg(args)


def escape_path_for_ffmpeg(path: str) -> str:
    escaped = path.replace("\\", "/")
    escaped = escaped.replace(":", "\\:")
    return escaped


def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    original_duration: float,
    dubbed_duration: float,
    extend_video: bool = False,
    subtitle_path: str = None,
    subtitle_align: int = 2
) -> None:
    """
    Muxes the original video stream with the new mixed audio stream.
    If extend_video is True and the dubbed audio is longer than the video,
    the final frame of the video is cloned and frozen to pad the video tail.
    Otherwise, the output is locked to the original video duration.
    Optionally burns subtitles into the output video.
    """
    logger.info(
        "Merging audio back into video",
        video=video_path,
        audio=audio_path,
        output=output_path,
        orig_dur=original_duration,
        dub_dur=dubbed_duration,
        extend=extend_video,
        sub=subtitle_path,
        sub_align=subtitle_align
    )
    
    if extend_video and dubbed_duration > original_duration:
        pad_duration = dubbed_duration - original_duration
        logger.info(f"Extending video tail by {pad_duration:.3f}s by freezing the final frame")
        
        filter_str = f"[0:v]tpad=stop_mode=clone:stop_duration={pad_duration:.3f}[v]"
        if subtitle_path:
            escaped_sub = escape_path_for_ffmpeg(subtitle_path)
            filter_str += f";[v]subtitles='{escaped_sub}':force_style='Alignment={subtitle_align}'[v]"
            
        args = [
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex", filter_str,
            "-map", "[v]",
            "-map", "1:a:0",
            "-c:v", "libx264",  # Re-encoding required when filtering video
            "-c:a", "aac",
            "-t", f"{dubbed_duration:.3f}",
            output_path
        ]
    else:
        if subtitle_path:
            logger.info("Burning subtitles into video (re-encoding required)")
            escaped_sub = escape_path_for_ffmpeg(subtitle_path)
            args = [
                "-i", video_path,
                "-i", audio_path,
                "-vf", f"subtitles='{escaped_sub}':force_style='Alignment={subtitle_align}'",
                "-c:v", "libx264",  # Re-encoding required when filtering video
                "-c:a", "aac",
                "-shortest",
                "-t", f"{original_duration:.3f}",
                output_path
            ]
        else:
            args = [
                "-i", video_path,
                "-i", audio_path,
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",     # Direct copy (no re-encoding) for speed and quality
                "-c:a", "aac",
                "-shortest",
                "-t", f"{original_duration:.3f}",
                output_path
            ]
        
    run_ffmpeg(args)
