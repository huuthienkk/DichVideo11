from typing import List, Tuple
from common.models import (
    SubtitleSegment,
    TimelineSegment,
    DurationReport,
    DurationRating,
    TimelineMode
)
from common.logging import get_logger

logger = get_logger("pipeline.timeline")

class TimelineBuilder:
    """
    TimelineBuilder calculates target start and end times for synthesized TTS clips,
    applying speed scaling rules and generating DurationReports.
    """
    def __init__(self, speed_limit_default: float = 1.5, speed_limit_max: float = 2.0):
        self.speed_limit_default = speed_limit_default
        self.speed_limit_max = speed_limit_max

    def build_timeline(
        self,
        segments: List[SubtitleSegment],
        actual_durations: List[float],
        audio_paths: List[str],
        mode: TimelineMode,
        video_duration: float
    ) -> Tuple[List[TimelineSegment], List[DurationReport]]:
        """
        Builds the dubbed timeline and computes duration statistics.
        
        Args:
            segments: Original subtitle segments with reference timestamps.
            actual_durations: Actual durations in seconds for each synthesized segment's TTS.
            audio_paths: Paths to the synthesized WAV files.
            mode: TimelineMode (SEQUENTIAL or ORIGINAL_SYNC).
            video_duration: Duration of the original video in seconds.
            
        Returns:
            Tuple of (List[TimelineSegment], List[DurationReport]).
        """
        if len(segments) != len(actual_durations) or len(segments) != len(audio_paths):
            raise ValueError(
                f"Mismatch in input lists: segments={len(segments)}, "
                f"durations={len(actual_durations)}, audio_paths={len(audio_paths)}"
            )

        timeline: List[TimelineSegment] = []
        reports: List[DurationReport] = []

        if mode == TimelineMode.SEQUENTIAL:
            last_end = 0.0
            for i, (seg, actual_dur, path) in enumerate(zip(segments, actual_durations, audio_paths)):
                # Segment N starts after Segment N-1 finishes, but preserving original gap if possible
                start_time = max(seg.start, last_end)
                end_time = start_time + actual_dur
                
                timeline_seg = TimelineSegment(
                    index=seg.index,
                    start=start_time,
                    end=end_time,
                    original_start=seg.start,
                    original_end=seg.end,
                    text=seg.text,
                    translated_text=seg.translated_text,
                    audio_path=path,
                    actual_duration=actual_dur,
                    speed_factor=1.0
                )
                timeline.append(timeline_seg)
                
                # Check if this segment exceeds video duration
                rating = DurationRating.OK
                msg = "Segment fits within timeline."
                if end_time > video_duration:
                    rating = DurationRating.WARNING
                    msg = f"Audio extends beyond video duration ({end_time:.2f}s > {video_duration:.2f}s)."
                
                report = DurationReport(
                    segment_index=seg.index,
                    original_duration=seg.end - seg.start,
                    actual_duration=actual_dur,
                    ratio=actual_dur / max(0.1, seg.end - seg.start),
                    rating=rating,
                    message=msg
                )
                reports.append(report)
                last_end = end_time

        elif mode == TimelineMode.ORIGINAL_SYNC:
            for i, (seg, actual_dur, path) in enumerate(zip(segments, actual_durations, audio_paths)):
                orig_dur = max(0.1, seg.end - seg.start)
                needed_speed = actual_dur / orig_dur

                speed_factor = 1.0
                final_dur = actual_dur
                rating = DurationRating.OK
                msg = "Segment fits within original duration."

                if actual_dur > orig_dur:
                    # Need to speed up
                    if needed_speed <= self.speed_limit_default:
                        # Inside default threshold (e.g. 1.15x)
                        speed_factor = needed_speed
                        final_dur = orig_dur
                        rating = DurationRating.OK
                        msg = f"Speed adjusted to {speed_factor:.2f}x to fit original duration."
                    elif needed_speed <= self.speed_limit_max:
                        # Inside maximum threshold (e.g. 2.0x)
                        speed_factor = needed_speed
                        final_dur = orig_dur
                        rating = DurationRating.WARNING
                        msg = f"Warning: Speed adjusted to {speed_factor:.2f}x (above default limit of {self.speed_limit_default}x)."
                    else:
                        # Exceeds maximum threshold — cap speed at max and let segment overflow
                        # (video will be slightly longer for this segment, which is acceptable)
                        speed_factor = self.speed_limit_max
                        final_dur = actual_dur / self.speed_limit_max
                        rating = DurationRating.SEVERE
                        msg = f"Severe: Speed capped at {speed_factor:.2f}x, segment will overflow by {final_dur - orig_dur:.2f}s (video will be slightly longer)."
                
                start_time = seg.start
                end_time = start_time + final_dur

                timeline_seg = TimelineSegment(
                    index=seg.index,
                    start=start_time,
                    end=end_time,
                    original_start=seg.start,
                    original_end=seg.end,
                    text=seg.text,
                    translated_text=seg.translated_text,
                    audio_path=path,
                    actual_duration=actual_dur,
                    speed_factor=speed_factor
                )
                timeline.append(timeline_seg)

                # Check if this segment overlaps with the next segment's original start
                if i < len(segments) - 1:
                    next_seg = segments[i + 1]
                    if end_time > next_seg.start:
                        rating = DurationRating.SEVERE
                        msg = f"Severe: Segment overflows and overlaps next segment by {end_time - next_seg.start:.2f}s."

                # Check if segment goes past video end
                if end_time > video_duration:
                    rating = DurationRating.SEVERE if rating == DurationRating.SEVERE else DurationRating.WARNING
                    msg += f" Audio extends beyond video duration ({end_time:.2f}s > {video_duration:.2f}s)."

                report = DurationReport(
                    segment_index=seg.index,
                    original_duration=orig_dur,
                    actual_duration=actual_dur,
                    ratio=needed_speed,
                    rating=rating,
                    message=msg
                )
                reports.append(report)

        return timeline, reports
