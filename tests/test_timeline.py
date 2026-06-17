import pytest
from common.models import SubtitleSegment, TimelineMode, DurationRating
from pipeline.timeline import TimelineBuilder

def test_timeline_builder_sequential_mode():
    builder = TimelineBuilder(speed_limit_default=1.15, speed_limit_max=1.25)
    
    segments = [
        SubtitleSegment(index=1, start=1.0, end=3.0, text="Hello"),
        SubtitleSegment(index=2, start=5.0, end=7.0, text="World")
    ]
    # Segment 1 actual TTS duration is 2.5s (exceeds original 2.0s duration but fits before segment 2 starts at 5.0)
    # Segment 2 actual TTS duration is 3.0s (exceeds original 2.0s duration)
    actual_durations = [2.5, 3.0]
    audio_paths = ["/path/1.wav", "/path/2.wav"]
    video_duration = 10.0

    timeline, reports = builder.build_timeline(
        segments=segments,
        actual_durations=actual_durations,
        audio_paths=audio_paths,
        mode=TimelineMode.SEQUENTIAL,
        video_duration=video_duration
    )

    assert len(timeline) == 2
    
    # Segment 1 should start at original start (1.0) because last_end (0.0) <= 1.0
    assert timeline[0].start == 1.0
    assert timeline[0].end == 3.5
    assert timeline[0].speed_factor == 1.0
    assert reports[0].rating == DurationRating.OK

    # Segment 2 should start at original start (5.0) because last_end of Segment 1 (3.5) <= 5.0
    assert timeline[1].start == 5.0
    assert timeline[1].end == 8.0
    assert timeline[1].speed_factor == 1.0
    assert reports[1].rating == DurationRating.OK


def test_timeline_builder_sequential_overflow():
    builder = TimelineBuilder(speed_limit_default=1.15, speed_limit_max=1.25)
    segments = [
        SubtitleSegment(index=1, start=1.0, end=3.0, text="Hello"),
        SubtitleSegment(index=2, start=4.0, end=5.0, text="World")
    ]
    # Segment 1 is extremely long (5.0s) which pushes Segment 2 start time to 6.0s
    actual_durations = [5.0, 2.0]
    audio_paths = ["/path/1.wav", "/path/2.wav"]
    video_duration = 7.0  # Video is 7.0s long

    timeline, reports = builder.build_timeline(
        segments=segments,
        actual_durations=actual_durations,
        audio_paths=audio_paths,
        mode=TimelineMode.SEQUENTIAL,
        video_duration=video_duration
    )

    # Segment 1 starts at 1.0, ends at 6.0
    assert timeline[0].start == 1.0
    assert timeline[0].end == 6.0
    assert reports[0].rating == DurationRating.OK

    # Segment 2 starts at max(4.0, 6.0) = 6.0, ends at 8.0
    assert timeline[1].start == 6.0
    assert timeline[1].end == 8.0
    # Segment 2 ends at 8.0s, which is greater than video_duration (7.0s) -> should yield WARNING
    assert reports[1].rating == DurationRating.WARNING


def test_timeline_builder_sync_mode_speedup():
    builder = TimelineBuilder(speed_limit_default=1.15, speed_limit_max=1.25)
    
    segments = [
        # Duration: 2.0s
        SubtitleSegment(index=1, start=1.0, end=3.0, text="A"),
        # Duration: 2.0s
        SubtitleSegment(index=2, start=4.0, end=6.0, text="B"),
        # Duration: 2.0s
        SubtitleSegment(index=3, start=7.0, end=9.0, text="C")
    ]
    actual_durations = [
        1.8, # Fits fine (no speedup needed)
        2.2, # Fits with 1.1x speedup (<= default 1.15x)
        2.4  # Fits with 1.2x speedup (> default 1.15x, <= max 1.25x)
    ]
    audio_paths = ["1.wav", "2.wav", "3.wav"]
    video_duration = 10.0

    timeline, reports = builder.build_timeline(
        segments=segments,
        actual_durations=actual_durations,
        audio_paths=audio_paths,
        mode=TimelineMode.ORIGINAL_SYNC,
        video_duration=video_duration
    )

    # Segment 1: OK
    assert timeline[0].start == 1.0
    assert timeline[0].end == 2.8
    assert timeline[0].speed_factor == 1.0
    assert reports[0].rating == DurationRating.OK

    # Segment 2: OK (1.1x speedup)
    assert timeline[1].start == 4.0
    assert timeline[1].end == 6.0
    assert abs(timeline[1].speed_factor - 1.1) < 0.01
    assert reports[1].rating == DurationRating.OK

    # Segment 3: WARNING (1.2x speedup)
    assert timeline[2].start == 7.0
    assert timeline[2].end == 9.0
    assert abs(timeline[2].speed_factor - 1.2) < 0.01
    assert reports[2].rating == DurationRating.WARNING


def test_timeline_builder_sync_mode_severe():
    builder = TimelineBuilder(speed_limit_default=1.15, speed_limit_max=1.25)
    
    segments = [
        # Duration: 2.0s
        SubtitleSegment(index=1, start=1.0, end=3.0, text="A"),
        # Duration: 2.0s
        SubtitleSegment(index=2, start=4.0, end=6.0, text="B")
    ]
    actual_durations = [
        3.0, # Needs 1.5x speedup -> capped at 1.25x -> actual duration = 2.4s -> ends at 3.4s -> no overlap
        3.5  # Needs 1.75x speedup -> capped at 1.25x -> actual duration = 2.8s -> ends at 6.8s -> overlaps nothing
    ]
    audio_paths = ["1.wav", "2.wav"]
    video_duration = 6.5 # Segment 2 ends at 6.8s, exceeding video_duration (6.5s)

    timeline, reports = builder.build_timeline(
        segments=segments,
        actual_durations=actual_durations,
        audio_paths=audio_paths,
        mode=TimelineMode.ORIGINAL_SYNC,
        video_duration=video_duration
    )

    # Segment 1: SEVERE (due to capping at 1.25x speedup)
    assert timeline[0].start == 1.0
    assert timeline[0].speed_factor == 1.25
    assert abs(timeline[0].end - 3.4) < 0.01
    assert reports[0].rating == DurationRating.SEVERE

    # Segment 2: SEVERE (capping + video duration overflow)
    assert timeline[1].start == 4.0
    assert timeline[1].speed_factor == 1.25
    assert abs(timeline[1].end - 6.8) < 0.01
    assert reports[1].rating == DurationRating.SEVERE


def test_timeline_builder_sync_mode_overlap():
    builder = TimelineBuilder(speed_limit_default=1.15, speed_limit_max=1.25)
    
    segments = [
        # Duration: 1.0s
        SubtitleSegment(index=1, start=1.0, end=2.0, text="A"),
        # Duration: 2.0s
        SubtitleSegment(index=2, start=2.2, end=4.2, text="B")
    ]
    # Segment 1 actual TTS is 2.0s -> needs 2.0x -> capped at 1.25x -> final duration = 1.6s -> ends at 2.6s.
    # This overflows past the next segment's start time (2.2s), causing an overlap!
    actual_durations = [2.0, 2.0]
    audio_paths = ["1.wav", "2.wav"]
    video_duration = 10.0

    timeline, reports = builder.build_timeline(
        segments=segments,
        actual_durations=actual_durations,
        audio_paths=audio_paths,
        mode=TimelineMode.ORIGINAL_SYNC,
        video_duration=video_duration
    )

    # Segment 1 should be rated SEVERE because end time (2.6s) > next start time (2.2s)
    assert timeline[0].end == 2.6
    assert reports[0].rating == DurationRating.SEVERE
    assert "overlaps next segment" in reports[0].message
