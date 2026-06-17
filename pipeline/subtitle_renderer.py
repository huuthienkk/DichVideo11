"""
subtitle_renderer.py — Generate ASS subtitle files with box background and burn into video.

ASS Color format: &HAABBGGRR (alpha, blue, green, red — each 2 hex digits)
  Alpha: 00 = fully opaque, FF = fully transparent
  OutlineColour with BorderStyle=3 → solid background box behind text
"""

import os
from dataclasses import dataclass
from typing import List, Literal

from audio.processor import run_ffmpeg
from common.logging import get_logger

logger = get_logger("pipeline.subtitle_renderer")


# ─────────────────────────────────────────────────────────────────
# Settings dataclass
# ─────────────────────────────────────────────────────────────────

@dataclass
class SubtitleStyle:
    """All visual settings for subtitle rendering."""
    background: Literal["white", "yellow"] = "white"
    font_size: int = 36
    # vertical_pct: 0 = bottom, 100 = top  (relative to 1920×1080 canvas)
    vertical_pct: int = 10
    padding: int = 12          # extra padding around text box (virtual px in 1920×1080)
    bold: bool = True

    # ── Derived colours ───────────────────────────────────────────
    @property
    def primary_colour(self) -> str:
        """ASS colour for text — always black."""
        return "&H00000000"   # alpha=00 (opaque), BGR=000000 (black)

    @property
    def back_colour(self) -> str:
        """ASS colour for box background."""
        alpha = "00"   # 00 = fully opaque solid background box
        if self.background == "yellow":
            # Yellow: RGB FF FF 00 → BGR 00 FF FF
            return f"&H{alpha}00FFFF"
        else:
            # White: RGB FF FF FF → BGR FF FF FF
            return f"&H{alpha}FFFFFF"


# ─────────────────────────────────────────────────────────────────
# Time formatting
# ─────────────────────────────────────────────────────────────────

def _fmt_ass_time(seconds: float) -> str:
    """Format seconds as ASS time: H:MM:SS.cc"""
    h  = int(seconds // 3600)
    m  = int((seconds % 3600) // 60)
    s  = int(seconds % 60)
    cs = int((seconds - int(seconds)) * 100)   # centiseconds
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


# ─────────────────────────────────────────────────────────────────
# ASS generation
# ─────────────────────────────────────────────────────────────────

_PLAY_RES_X = 1920
_PLAY_RES_Y = 1080


def generate_ass(segments, style: SubtitleStyle) -> str:
    """
    Generate an ASS subtitle string from translated segments.

    Args:
        segments:  List of SubtitleSegment (or dicts) with .start, .end, .translated_text
        style:     SubtitleStyle controlling appearance and position.

    Returns:
        ASS file content as a string.
    """
    bold_flag = "-1" if style.bold else "0"

    # Vertical position: 0% → bottom (Y ≈ 1060), 100% → top (Y ≈ 20)
    y_bottom = _PLAY_RES_Y - 20
    y_top    = 20
    y_pos    = int(y_bottom - (style.vertical_pct / 100.0) * (y_bottom - y_top))
    x_pos    = _PLAY_RES_X // 2   # always horizontally centered

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {_PLAY_RES_X}\n"
        f"PlayResY: {_PLAY_RES_Y}\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{style.font_size},"
        f"{style.primary_colour},&H000000FF,{style.back_colour},&H00000000,"
        f"{bold_flag},0,0,0,100,100,0,0,"
        # BorderStyle=3 → opaque box, Outline=4, Shadow=0, Alignment=2 (bottom-center)
        f"3,4,0,2,{style.padding},{style.padding},{style.padding},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = [header]
    for seg in segments:
        # Support both dict and SubtitleSegment dataclass
        if isinstance(seg, dict):
            start = seg.get("start", 0.0)
            end   = seg.get("end", 0.0)
            text  = seg.get("translated_text", "")
        else:
            start = seg.start
            end   = seg.end
            text  = seg.translated_text or ""

        if not text.strip():
            continue

        # Escape special ASS characters
        text = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        # Replace newlines with ASS line break
        text = text.replace("\n", "\\N")

        # \an2 (bottom-center) with \pos keeps horizontal centering
        override = f"{{\\an2\\pos({x_pos},{y_pos})}}"

        lines.append(
            f"Dialogue: 0,{_fmt_ass_time(start)},{_fmt_ass_time(end)},"
            f"Default,,0,0,0,,{override}{text}"
        )

    return "\n".join(lines) + "\n"


def save_ass(segments, style: SubtitleStyle, output_path: str) -> str:
    """Generate and save an ASS file. Returns output_path."""
    content = generate_ass(segments, style)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("ASS subtitle file saved", path=output_path)
    return output_path


# ─────────────────────────────────────────────────────────────────
# FFmpeg burn-in
# ─────────────────────────────────────────────────────────────────

def burn_subtitles(
    video_path: str,
    ass_path: str,
    output_path: str,
) -> str:
    """
    Burn ASS subtitles into a video using FFmpeg's ass filter.
    Returns output_path.
    """
    # Escape Windows backslashes for FFmpeg filter string
    ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")

    logger.info("Burning ASS subtitles", video=video_path, ass=ass_path, output=output_path)
    run_ffmpeg([
        "-i", video_path,
        "-vf", f"ass='{ass_escaped}'",
        "-c:a", "copy",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        output_path,
    ])
    logger.info("Subtitle burn complete", output=output_path)
    return output_path
