import os
import shutil
from huggingface_hub import snapshot_download, hf_hub_download
from common.logging import get_logger

logger = get_logger("pipeline.download_manager")

class ModelDownloadManager:
    """
    Manages downloading and placing AI models for local/offline execution.
    """
    def __init__(self, base_models_dir: str = "models"):
        self.base_models_dir = os.path.abspath(base_models_dir)
        os.makedirs(self.base_models_dir, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────
    # Whisper ASR Models
    # ─────────────────────────────────────────────────────────────────

    def _download_whisper(self, size: str) -> str:
        """Generic downloader for any faster-whisper model size."""
        dest_dir = os.path.join(self.base_models_dir, f"whisper-{size}")
        repo_map = {
            "tiny":   "Systran/faster-whisper-tiny",
            "base":   "Systran/faster-whisper-base",
            "small":  "Systran/faster-whisper-small",
            "medium": "Systran/faster-whisper-medium",
            "large-v3": "Systran/faster-whisper-large-v3",
        }
        repo_id = repo_map.get(size)
        if not repo_id:
            raise ValueError(f"Unknown whisper size: {size}")
        logger.info(f"Downloading Faster-Whisper {size} model to {dest_dir}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=dest_dir,
            local_dir_use_symlinks=False
        )
        logger.info(f"Faster-Whisper {size} model downloaded successfully")
        return dest_dir

    def download_whisper_tiny(self) -> str:
        return self._download_whisper("tiny")

    def download_whisper_base(self) -> str:
        return self._download_whisper("base")

    def download_whisper_small(self) -> str:
        return self._download_whisper("small")

    def download_whisper_medium(self) -> str:
        return self._download_whisper("medium")

    def download_whisper_large_v3(self) -> str:
        return self._download_whisper("large-v3")

    # ─────────────────────────────────────────────────────────────────
    # Translation GGUF Models
    # ─────────────────────────────────────────────────────────────────

    def _download_gguf(self, repo_id: str, filename: str, dest_subdir: str = "translator") -> str:
        """Generic single-file GGUF downloader."""
        dest_dir = os.path.join(self.base_models_dir, dest_subdir)
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, filename)
        logger.info(f"Downloading GGUF: {repo_id}/{filename} → {dest_path}")
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=dest_dir,
            local_dir_use_symlinks=False
        )
        # Flatten to dest_dir root
        flat_path = os.path.join(dest_dir, os.path.basename(filename))
        if downloaded_path != flat_path and os.path.exists(downloaded_path):
            shutil.move(downloaded_path, flat_path)
        logger.info(f"GGUF downloaded successfully to {flat_path}")
        return flat_path

    def _download_gguf_sharded(
        self, repo_id: str, shard_pattern: str,
        merged_name: str, dest_subdir: str = "translator"
    ) -> str:
        """
        Downloads a sharded GGUF model (multiple part files) from HuggingFace.
        llama.cpp can load sharded GGUFs by pointing to the first shard.

        Args:
            repo_id:      HuggingFace repo id.
            shard_pattern: Glob pattern matching shard files, e.g. '*-q4_k_m-*'.
            merged_name:  Canonical name to use for the first shard (returned path).
            dest_subdir:  Subdirectory under base_models_dir.
        Returns:
            Path to the first shard file (pass this to llama.cpp).
        """
        from huggingface_hub import list_repo_files
        import fnmatch

        dest_dir = os.path.join(self.base_models_dir, dest_subdir)
        os.makedirs(dest_dir, exist_ok=True)

        # Find matching shard filenames
        all_files = list(list_repo_files(repo_id))
        shard_files = sorted([
            f for f in all_files
            if fnmatch.fnmatch(f.lower(), shard_pattern.lower()) and f.endswith('.gguf')
        ])

        if not shard_files:
            raise FileNotFoundError(
                f"No shards matching '{shard_pattern}' found in repo '{repo_id}'. "
                f"Available: {[f for f in all_files if f.endswith('.gguf')]}"
            )

        logger.info(f"Downloading {len(shard_files)} shard(s) for {repo_id} pattern={shard_pattern}")

        first_path = None
        for shard in shard_files:
            logger.info(f"  Downloading shard: {shard}")
            dl = hf_hub_download(
                repo_id=repo_id,
                filename=shard,
                local_dir=dest_dir,
                local_dir_use_symlinks=False
            )
            flat = os.path.join(dest_dir, os.path.basename(shard))
            if dl != flat and os.path.exists(dl):
                shutil.move(dl, flat)
            if first_path is None:
                first_path = flat

        logger.info(f"All shards downloaded to {dest_dir}. First shard: {first_path}")
        return first_path

    def download_qwen_translator(self) -> str:
        """Qwen 2.5 1.5B — fast but small, single file (1.0 GB)."""
        return self._download_gguf(
            repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            filename="qwen2.5-1.5b-instruct-q4_k_m.gguf"
        )

    def download_qwen_7b_translator(self) -> str:
        """Qwen 2.5 7B Q3_K_M — single file, good quality (3.2 GB)."""
        # Q3_K_M is the smallest single (non-split) quantization for 7B
        return self._download_gguf(
            repo_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
            filename="qwen2.5-7b-instruct-q3_k_m.gguf"
        )

    def download_qwen_7b_q4_translator(self) -> str:
        """Qwen 2.5 7B Q4_K_M — sharded (2 parts, ~4.7 GB total). Higher quality."""
        return self._download_gguf_sharded(
            repo_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
            shard_pattern="*q4_k_m*",
            merged_name="qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
        )

    def download_qwen_14b_translator(self) -> str:
        """Qwen 2.5 14B Q3_K_M — sharded (2 parts, ~6.2 GB). Highest offline quality."""
        return self._download_gguf_sharded(
            repo_id="Qwen/Qwen2.5-14B-Instruct-GGUF",
            shard_pattern="*q3_k_m*",
            merged_name="qwen2.5-14b-instruct-q3_k_m-00001-of-00002.gguf"
        )

    def download_gemma3_4b_translator(self) -> str:
        """Google Gemma 3 4B — single file, great for Asian languages (2.5 GB)."""
        return self._download_gguf(
            repo_id="google/gemma-3-4b-it-qat-q4_0-gguf",
            filename="gemma-3-4b-it-q4_0.gguf"
        )

    # ─────────────────────────────────────────────────────────────────
    # Piper TTS Models (Vietnamese)
    # ─────────────────────────────────────────────────────────────────

    def _download_piper_vi(self, quality: str, voice_name: str) -> str:
        """
        Downloads a Piper Vietnamese voice model from rhasspy/piper-voices.
        quality: 'x_low', 'low', 'medium', 'high'
        voice_name: e.g. 'vivos', '25hours'
        """
        dest_dir = os.path.join(self.base_models_dir, "tts")
        os.makedirs(dest_dir, exist_ok=True)

        repo_id = "rhasspy/piper-voices"
        base_name = f"vi_VN-{voice_name}-{quality}"
        hf_prefix = f"vi/vi_VN/{voice_name}/{quality}"
        onnx_file = f"{hf_prefix}/{base_name}.onnx"
        json_file  = f"{hf_prefix}/{base_name}.onnx.json"

        flat_onnx = os.path.join(dest_dir, f"{base_name}.onnx")
        flat_json  = os.path.join(dest_dir, f"{base_name}.onnx.json")

        logger.info(f"Downloading Piper TTS {base_name}...")

        path_onnx = hf_hub_download(
            repo_id=repo_id, filename=onnx_file,
            local_dir=dest_dir, local_dir_use_symlinks=False
        )
        path_json = hf_hub_download(
            repo_id=repo_id, filename=json_file,
            local_dir=dest_dir, local_dir_use_symlinks=False
        )

        for src, dst in [(path_onnx, flat_onnx), (path_json, flat_json)]:
            if os.path.exists(src) and src != dst:
                shutil.move(src, dst)

        # Clean up nested HF directories
        nested_dir = os.path.join(dest_dir, "vi")
        if os.path.exists(nested_dir):
            try:
                shutil.rmtree(nested_dir)
            except Exception as e:
                logger.warning("Failed to clean nested tts directories", error=str(e))

        logger.info(f"Piper TTS {base_name} downloaded to {flat_onnx}")
        return flat_onnx

    def download_piper_tts(self) -> str:
        """Piper vivos x_low — fastest, lowest quality (27 MB)."""
        return self._download_piper_vi("x_low", "vivos")

    def download_piper_vivos_medium(self) -> str:
        """Piper vivos medium — good quality (63 MB)."""
        return self._download_piper_vi("medium", "vivos")

    def download_piper_25hours_medium(self) -> str:
        """Piper 25hours medium — natural sounding, high quality (63 MB)."""
        return self._download_piper_vi("medium", "25hours")

    def download_piper_25hours_high(self) -> str:
        """Piper 25hours high — best offline quality (117 MB)."""
        return self._download_piper_vi("high", "25hours")

    def download_piper_vais1000_medium(self) -> str:
        """Piper vais1000 medium — high offline quality (60 MB)."""
        return self._download_piper_vi("medium", "vais1000")

    # ─────────────────────────────────────────────────────────────────
    # Bundles
    # ─────────────────────────────────────────────────────────────────

    def download_all(self):
        """Downloads all models required for the MVP pipeline."""
        self.download_whisper_tiny()
        self.download_qwen_translator()
        self.download_piper_tts()
        logger.info("All MVP models downloaded successfully!")

    def download_recommended(self):
        """Downloads recommended models for best quality/speed balance."""
        self.download_whisper_small()
        self.download_qwen_7b_translator()
        self.download_piper_25hours_medium()
        logger.info("Recommended quality models downloaded successfully!")
