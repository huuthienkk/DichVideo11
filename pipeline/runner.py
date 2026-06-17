import json
import os
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple
from common.models import (
    JobConfig,
    SubtitleSegment,
    TimelineSegment,
    DurationReport,
    TimelineMode,
    DurationRating
)
from common.logging import get_logger
from cache.manager import CacheManager
from plugins.registry import PluginRegistry, discover_plugins
from pipeline.model_manager import ModelManager
from pipeline.timeline import TimelineBuilder
from audio.processor import mix_audio
from video.processor import extract_audio, merge_audio_video, get_video_duration

logger = get_logger("pipeline.runner")

class PipelineRunner:
    """
    PipelineRunner coordinates the end-to-end video translation and dubbing process.
    It manages state, checkpoints for crash recovery, cache queries, and sequential
    VRAM usage via ModelManager.
    """
    def __init__(
        self,
        config: JobConfig,
        cache_manager: CacheManager,
        model_manager: ModelManager,
        checkpoint_dir: Optional[str] = None
    ):
        self.config = config
        self.cache = cache_manager
        self.model_manager = model_manager
        
        self.checkpoint_dir = checkpoint_dir or config.output_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.checkpoint_path = os.path.join(self.checkpoint_dir, "checkpoint.json")
        
        # State initialization
        self.state = {
            "completed_stages": [],
            "stage_data": {},
            "video_duration": 0.0
        }
        
        # Ensure plugins are discovered
        discover_plugins("plugins.implementations")

    def load_checkpoint(self) -> bool:
        """
        Attempts to load checkpoint file. Returns True if successfully resumed.
        """
        if os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    self.state["completed_stages"] = loaded.get("completed_stages", [])
                    self.state["stage_data"] = loaded.get("stage_data", {})
                    self.state["video_duration"] = loaded.get("video_duration", 0.0)
                    logger.info("Resumed from checkpoint", checkpoint=self.checkpoint_path, stages=self.state["completed_stages"])
                    return True
            except Exception as e:
                logger.error("Failed to load checkpoint file, starting fresh", error=str(e))
        return False

    def save_checkpoint(self) -> None:
        """
        Saves current state to the checkpoint file.
        """
        try:
            with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2, ensure_ascii=False)
            logger.debug("Checkpoint saved", path=self.checkpoint_path)
        except Exception as e:
            logger.error("Failed to save checkpoint", error=str(e))

    def clear_checkpoint(self) -> None:
        """
        Deletes the checkpoint file on successful completion.
        """
        if os.path.exists(self.checkpoint_path):
            try:
                os.remove(self.checkpoint_path)
                logger.info("Cleared checkpoint on success")
            except Exception as e:
                logger.warning("Could not clear checkpoint file", error=str(e))

    def run(self, progress_callback: Optional[Callable[[str, float], None]] = None) -> str:
        """
        Executes the entire pipeline.
        
        Args:
            progress_callback: Optional function callable(stage_name, progress_pct)
            
        Returns:
            The path to the final output dubbed video.
        """
        # Load checkpoint if present
        self.load_checkpoint()
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        # Determine original video duration
        if self.state["video_duration"] <= 0.0:
            self.state["video_duration"] = get_video_duration(self.config.video_path)
            self.save_checkpoint()

        stages = [
            ("audio_extraction", self._stage_audio_extraction),
            ("voice_separation", self._stage_voice_separation),
            ("asr", self._stage_asr),
            ("translation", self._stage_translation),
            ("tts", self._stage_tts),
            ("timeline_build", self._stage_timeline_build),
            ("audio_mixing", self._stage_audio_mixing),
            ("render", self._stage_render)
        ]

        total_stages = len(stages)
        for idx, (stage_name, stage_fn) in enumerate(stages):
            pct = (idx / total_stages) * 100.0
            if progress_callback:
                progress_callback(stage_name, pct)

            if stage_name in self.state["completed_stages"]:
                logger.info(f"Stage '{stage_name}' already completed, skipping.")
                continue

            logger.info(f"--- Starting Stage: {stage_name} ---")
            
            try:
                stage_fn()
                self.state["completed_stages"].append(stage_name)
                self.save_checkpoint()
            except Exception as e:
                logger.error(f"Stage '{stage_name}' failed", error=str(e))
                raise e

        if progress_callback:
            progress_callback("completed", 100.0)

        # Clear checkpoint and return output path
        output_video = self.state["stage_data"]["render"]["output_video"]
        self.clear_checkpoint()
        return output_video

    def _stage_audio_extraction(self) -> None:
        # 1. Compute Cache Key
        params = {"sample_rate": 44100, "channels": 2}
        cache_key = self.cache.compute_stage_key(
            stage_name="audio_extraction",
            parameters=params,
            input_file_paths=[self.config.video_path]
        )
        
        # 2. Check Cache
        cached = self.cache.get(cache_key)
        if cached:
            logger.info("Cache hit for audio_extraction")
            self.state["stage_data"]["audio_extraction"] = {
                "cache_key": cache_key,
                "audio_path": cached["files"]["audio"]
            }
            return

        # 3. Cache Miss - Run FFmpeg
        audio_path = os.path.join(self.config.output_dir, "extracted_audio.wav")
        extract_audio(self.config.video_path, audio_path)
        
        # 4. Save Cache
        cached_files = self.cache.put(
            cache_key=cache_key,
            stage_name="audio_extraction",
            parameters=params,
            output_metadata={},
            output_files={"audio": audio_path}
        )
        
        # Clean temp file
        if os.path.exists(audio_path):
            os.remove(audio_path)
            
        self.state["stage_data"]["audio_extraction"] = {
            "cache_key": cache_key,
            "audio_path": cached_files["audio"]
        }

    def _stage_voice_separation(self) -> None:
        audio_path = self.state["stage_data"]["audio_extraction"]["audio_path"]
        upstream_key = self.state["stage_data"]["audio_extraction"]["cache_key"]
        
        params = {
            "plugin": self.config.separator_plugin,
            "model_path": self.config.model_paths.get("separator"),
        }
        cache_key = self.cache.compute_stage_key(
            stage_name="voice_separation",
            parameters=params,
            input_file_paths=[audio_path],
            upstream_keys=[upstream_key]
        )
        
        cached = self.cache.get(cache_key)
        if cached:
            logger.info("Cache hit for voice_separation")
            self.state["stage_data"]["voice_separation"] = {
                "cache_key": cache_key,
                "vocals_path": cached["files"]["vocals"],
                "background_path": cached["files"]["background"]
            }
            return

        # Initialize separator plugin using ModelManager (sequential GPU load check)
        plugin_class = PluginRegistry.get_separator(self.config.separator_plugin)
        separator = self.model_manager.load_model(
            model_id=f"separator_{self.config.separator_plugin}",
            loader_fn=lambda: plugin_class()
        )
        
        temp_dir = os.path.join(self.config.output_dir, "temp_sep")
        os.makedirs(temp_dir, exist_ok=True)
        
        stems = separator.separate(
            audio_path=audio_path,
            output_dir=temp_dir,
            model_path=self.config.model_paths.get("separator")
        )
        
        cached_files = self.cache.put(
            cache_key=cache_key,
            stage_name="voice_separation",
            parameters=params,
            output_metadata={},
            output_files={
                "vocals": stems["vocals"],
                "background": stems["background"]
            }
        )
        
        # Clean temp
        for f in stems.values():
            if os.path.exists(f):
                os.remove(f)
        if os.path.exists(temp_dir):
            try:
                os.rmdir(temp_dir)
            except Exception:
                pass

        # Unload separator from ModelManager to free VRAM for ASR
        self.model_manager.unload_active_model()
        
        self.state["stage_data"]["voice_separation"] = {
            "cache_key": cache_key,
            "vocals_path": cached_files["vocals"],
            "background_path": cached_files["background"]
        }

    def _stage_asr(self) -> None:
        vocals_path = self.state["stage_data"]["voice_separation"]["vocals_path"]
        upstream_key = self.state["stage_data"]["voice_separation"]["cache_key"]
        
        # source_language=None means Whisper will auto-detect the language
        src_lang = self.config.source_language  # e.g. 'en', 'zh', 'ja', None
        params = {
            "plugin": self.config.asr_plugin,
            "source_language": src_lang or "auto",
            "model_path": self.config.model_paths.get("asr"),
        }
        cache_key = self.cache.compute_stage_key(
            stage_name="asr",
            parameters=params,
            input_file_paths=[vocals_path],
            upstream_keys=[upstream_key]
        )

        cached = self.cache.get(cache_key)
        if cached:
            logger.info("Cache hit for ASR")
            self.state["stage_data"]["asr"] = {
                "cache_key": cache_key,
                "segments": cached["metadata"]["segments"]
            }
            return

        plugin_class = PluginRegistry.get_asr(self.config.asr_plugin)
        asr = self.model_manager.load_model(
            model_id=f"asr_{self.config.asr_plugin}",
            loader_fn=lambda: plugin_class()
        )
        
        segments = asr.transcribe(
            audio_path=vocals_path,
            language=src_lang,  # Pass None for auto-detect, or 'zh', 'en', etc.
            model_path=self.config.model_paths.get("asr")
        )
        
        segments_dict = [asdict(s) for s in segments]
        
        self.cache.put(
            cache_key=cache_key,
            stage_name="asr",
            parameters=params,
            output_metadata={"segments": segments_dict},
            output_files={}
        )
        
        self.model_manager.unload_active_model()
        
        self.state["stage_data"]["asr"] = {
            "cache_key": cache_key,
            "segments": segments_dict
        }

    def _stage_translation(self) -> None:
        raw_segments = self.state["stage_data"]["asr"]["segments"]
        segments = [SubtitleSegment(**s) if isinstance(s, dict) else s for s in raw_segments]
        upstream_key = self.state["stage_data"]["asr"]["cache_key"]
        
        segments_dict = [asdict(s) for s in segments]
        src_lang = self.config.source_language or "auto"
        tgt_lang = self.config.target_language
        llama_extra = getattr(self, "_llama_config", {})
        params = {
            "plugin": self.config.translator_plugin,
            "style": self.config.translation_style.value,
            "source_language": src_lang,
            "target_language": tgt_lang,
            "model_path": self.config.model_paths.get("translator"),
            "config": llama_extra,
        }
        cache_key = self.cache.compute_stage_key(
            stage_name="translation",
            parameters=params,
            input_file_paths=[],
            upstream_keys=[upstream_key]
        )
        
        cached = self.cache.get(cache_key)
        if cached:
            logger.info("Cache hit for translation")
            self.state["stage_data"]["translation"] = {
                "cache_key": cache_key,
                "translated_segments": cached["metadata"]["translated_segments"]
            }
            return

        plugin_class = PluginRegistry.get_translator(self.config.translator_plugin)
        translator = self.model_manager.load_model(
            model_id=f"translator_{self.config.translator_plugin}",
            loader_fn=lambda: plugin_class()
        )
        
        # Merge GPU/context settings injected by caller (e.g. from UI settings)
        llama_extra = getattr(self, "_llama_config", {})
        translator_config = {
            "source_language": self.config.source_language,
            "target_language": self.config.target_language,
            **llama_extra,
        }
        translated_segments = translator.translate(
            segments=segments,
            style=self.config.translation_style,
            model_path=self.config.model_paths.get("translator"),
            config=translator_config
        )
        
        trans_dict = [asdict(s) for s in translated_segments]
        self.cache.put(
            cache_key=cache_key,
            stage_name="translation",
            parameters=params,
            output_metadata={"translated_segments": trans_dict},
            output_files={}
        )
        
        self.model_manager.unload_active_model()
        
        self.state["stage_data"]["translation"] = {
            "cache_key": cache_key,
            "translated_segments": trans_dict
        }

    def _stage_tts(self) -> None:
        raw_translated = self.state["stage_data"]["translation"]["translated_segments"]
        translated_segments = [SubtitleSegment(**s) if isinstance(s, dict) else s for s in raw_translated]
        upstream_key = self.state["stage_data"]["translation"]["cache_key"]
        
        tts_extra = getattr(self, "_tts_config", {}) or {}
        params = {
            "plugin": self.config.tts_plugin,
            "model_path": self.config.model_paths.get("tts"),
            "config": tts_extra,
        }
        cache_key = self.cache.compute_stage_key(
            stage_name="tts",
            parameters=params,
            input_file_paths=[],
            upstream_keys=[upstream_key]
        )
        
        cached = self.cache.get(cache_key)
        if cached:
            logger.info("Cache hit for TTS")
            # The cached files are listed inside files dict, we need to map them back
            durations = cached["metadata"]["durations"]
            audio_paths = [cached["files"][f"segment_{i}"] for i in range(len(durations))]
            self.state["stage_data"]["tts"] = {
                "cache_key": cache_key,
                "durations": durations,
                "audio_paths": audio_paths
            }
            return

        plugin_class = PluginRegistry.get_tts(self.config.tts_plugin)
        tts = self.model_manager.load_model(
            model_id=f"tts_{self.config.tts_plugin}",
            loader_fn=lambda: plugin_class()
        )
        
        durations: List[float] = []
        audio_paths: List[str] = []
        temp_files: Dict[str, str] = {}
        
        temp_dir = os.path.join(self.config.output_dir, "temp_tts")
        os.makedirs(temp_dir, exist_ok=True)
        
        for idx, seg in enumerate(translated_segments):
            # Synthesize segment text
            seg_path = os.path.join(temp_dir, f"seg_{seg.index}.wav")
            # Merge tts_config injected by caller (e.g. length_scale, voice, rate from UI)
            tts_extra = getattr(self, "_tts_config", {}) or {}
            dur = tts.synthesize(
                text=seg.translated_text,
                output_path=seg_path,
                model_path=self.config.model_paths.get("tts"),
                config=tts_extra if tts_extra else None
            )
            durations.append(dur)
            temp_files[f"segment_{idx}"] = seg_path
            
        cached_files = self.cache.put(
            cache_key=cache_key,
            stage_name="tts",
            parameters=params,
            output_metadata={"durations": durations},
            output_files=temp_files
        )
        
        # Clean temp
        for f in temp_files.values():
            if os.path.exists(f):
                os.remove(f)
        if os.path.exists(temp_dir):
            try:
                os.rmdir(temp_dir)
            except Exception:
                pass
                
        self.model_manager.unload_active_model()
        
        # Map resolved audio paths
        audio_paths = [cached_files[f"segment_{i}"] for i in range(len(durations))]
        
        self.state["stage_data"]["tts"] = {
            "cache_key": cache_key,
            "durations": durations,
            "audio_paths": audio_paths
        }

    def _stage_timeline_build(self) -> None:
        raw_translated = self.state["stage_data"]["translation"]["translated_segments"]
        translated_segments = [SubtitleSegment(**s) if isinstance(s, dict) else s for s in raw_translated]
        durations = self.state["stage_data"]["tts"]["durations"]
        audio_paths = self.state["stage_data"]["tts"]["audio_paths"]
        
        builder = TimelineBuilder(
            speed_limit_default=self.config.speed_limit_default,
            speed_limit_max=self.config.speed_limit_max
        )
        
        timeline, reports = builder.build_timeline(
            segments=translated_segments,
            actual_durations=durations,
            audio_paths=audio_paths,
            mode=self.config.timeline_mode,
            video_duration=self.state["video_duration"]
        )
        
        # Print duration analysis reports to structured log
        for r in reports:
            if r.rating == DurationRating.SEVERE:
                logger.error("Timeline Segment SEVERE Warning", segment=r.segment_index, message_details=r.message)
            elif r.rating == DurationRating.WARNING:
                logger.warning("Timeline Segment Warning", segment=r.segment_index, message_details=r.message)
            else:
                logger.info("Timeline Segment OK", segment=r.segment_index, message_details=r.message)

        self.state["stage_data"]["timeline_build"] = {
            "timeline": [asdict(t) for t in timeline],
            "reports": [asdict(r) for r in reports]
        }

    def _stage_audio_mixing(self) -> None:
        # Load background path from separation stage
        bg_audio_path = self.state["stage_data"]["voice_separation"]["background_path"]
        
        # Deserialize timeline segments
        timeline = [TimelineSegment(**t) for t in self.state["stage_data"]["timeline_build"]["timeline"]]
        
        output_mixed_path = os.path.join(self.config.output_dir, "mixed_dub.wav")
        mix_audio(
            bg_audio_path=bg_audio_path,
            segments=timeline,
            output_path=output_mixed_path
        )
        
        self.state["stage_data"]["audio_mixing"] = {
            "mixed_audio_path": output_mixed_path
        }

    def _stage_render(self) -> None:
        mixed_audio = self.state["stage_data"]["audio_mixing"]["mixed_audio_path"]
        
        output_video_path = os.path.join(self.config.output_dir, "final_dubbed.mp4")
        
        # Calculate dubbed duration from timeline segments
        timeline = self.state["stage_data"]["timeline_build"]["timeline"]
        dubbed_duration = max([t["end"] for t in timeline]) if timeline else self.state["video_duration"]
        
        extend_video = (self.config.timeline_mode == TimelineMode.SEQUENTIAL)
        
        # Generate subtitles (.srt)
        srt_path = os.path.join(self.config.output_dir, "subtitles.srt")
        
        def format_srt_time(seconds: float) -> str:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            ms = int((seconds - int(seconds)) * 1000)
            return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
            
        try:
            with open(srt_path, "w", encoding="utf-8") as f:
                for idx, seg in enumerate(timeline, 1):
                    start_val = seg.get("start") if isinstance(seg, dict) else seg.start
                    end_val = seg.get("end") if isinstance(seg, dict) else seg.end
                    text_val = seg.get("translated_text") if isinstance(seg, dict) else seg.translated_text
                    f.write(f"{idx}\n")
                    f.write(f"{format_srt_time(start_val)} --> {format_srt_time(end_val)}\n")
                    f.write(f"{text_val}\n\n")
            logger.info("Generated subtitles SRT file", path=srt_path)
        except Exception as e:
            logger.warning("Failed to generate subtitles SRT file", error=str(e))
            
        subtitle_path = getattr(self.config, "subtitle_path", None)
        subtitle_align = getattr(self.config, "subtitle_align", 0)
        
        if subtitle_path is None and subtitle_align > 0:
            subtitle_path = srt_path
            
        merge_audio_video(
            video_path=self.config.video_path,
            audio_path=mixed_audio,
            output_path=output_video_path,
            original_duration=self.state["video_duration"],
            dubbed_duration=dubbed_duration,
            extend_video=extend_video,
            subtitle_path=subtitle_path,
            subtitle_align=subtitle_align
        )
        
        # Clean temporary mixed WAV from working output folder (since it is already in final video)
        if os.path.exists(mixed_audio):
            try:
                os.remove(mixed_audio)
            except Exception as e:
                logger.warning("Could not clean mixed audio file", error=str(e))
                
        self.state["stage_data"]["render"] = {
            "output_video": output_video_path
        }
