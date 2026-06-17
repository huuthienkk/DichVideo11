from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

class DurationRating(str, Enum):
    OK = "OK"
    WARNING = "WARNING"
    SEVERE = "SEVERE"

class JobStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    PAUSED = "PAUSED"

class TimelineMode(str, Enum):
    SEQUENTIAL = "sequential"
    ORIGINAL_SYNC = "original_sync"

class TranslationStyle(str, Enum):
    FAITHFUL = "faithful"
    NATURAL = "natural"
    DUB = "dub"

@dataclass
class SubtitleSegment:
    index: int
    start: float  # In seconds
    end: float    # In seconds
    text: str
    translated_text: str = ""

@dataclass
class TimelineSegment:
    index: int
    start: float           # Target start time in dubbed timeline (seconds)
    end: float             # Target end time in dubbed timeline (seconds)
    original_start: float  # Original start time (seconds)
    original_end: float    # Original end time (seconds)
    text: str
    translated_text: str
    audio_path: str        # Path to synthesized TTS WAV file
    actual_duration: float # Actual duration of synthesized audio in seconds
    speed_factor: float = 1.0  # Speed factor applied to audio segment (e.g. 1.0 - 1.25)

@dataclass
class DurationReport:
    segment_index: int
    original_duration: float
    actual_duration: float
    ratio: float
    rating: DurationRating
    message: str

@dataclass
class JobConfig:
    video_path: str
    output_dir: str
    timeline_mode: TimelineMode = TimelineMode.SEQUENTIAL
    translation_style: TranslationStyle = TranslationStyle.FAITHFUL
    asr_plugin: str = "faster_whisper"
    translator_plugin: str = "llama_cpp"
    tts_plugin: str = "piper"
    separator_plugin: str = "demucs"
    # source_language: language code of the audio in the input video (e.g. 'en', 'zh', 'ja', 'ko')
    # Pass None to let Whisper auto-detect the language.
    source_language: Optional[str] = None
    # target_language: language code of the translation output (e.g. 'vi', 'en')
    target_language: str = "vi"
    # Deprecated alias kept for backwards compatibility — maps to target_language
    language: str = "vi"
    speed_limit_default: float = 1.5
    speed_limit_max: float = 2.0
    model_paths: Dict[str, str] = field(default_factory=dict)
    subtitle_path: Optional[str] = None
    subtitle_align: int = 0  # 0: None, 2: Bottom Center, 6: Top Center, 10: Middle Center

    def __post_init__(self):
        # Sync language alias: if target_language was not set but language was, propagate it.
        # Priority: target_language wins if it differs from default.
        if self.target_language == "vi" and self.language != "vi":
            self.target_language = self.language
        else:
            self.language = self.target_language

@dataclass
class Job:
    id: str
    config: JobConfig
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    error_message: Optional[str] = None
    created_at: float = 0.0
    updated_at: float = 0.0
