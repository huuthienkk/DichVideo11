import os
import sys
import subprocess
from typing import Dict, Optional
from common.logging import get_logger
from plugins.base import BaseSeparator
from plugins.registry import PluginRegistry

logger = get_logger("plugins.demucs_sep")

@PluginRegistry.register_separator()
class DemucsSeparator(BaseSeparator):
    """
    Separates vocals and background stems from an audio track using Demucs.
    """
    @classmethod
    def get_name(cls) -> str:
        return "demucs"

    @classmethod
    def get_description(cls) -> str:
        return "Audio source separator using Demucs (htdemucs/hybrid transformer)."

    def separate(
        self, 
        audio_path: str, 
        output_dir: str, 
        model_path: Optional[str] = None,
        device: str = "cpu"
    ) -> Dict[str, str]:
        """
        Executes Demucs separation in a subprocess.
        """
        logger.info("Starting audio separation via Demucs", audio=audio_path, device=device)
        
        # Enforce cpu or cuda device
        device_arg = "cuda" if device == "cuda" else "cpu"
        
        # Run python with monkeypatched torchaudio as a subprocess to avoid DLL loader issues with torchcodec
        monkeypatch_code = (
            "import sys\n"
            "import torchaudio\n"
            "import soundfile as sf\n"
            "import torch\n"
            "def sf_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None, keep_format=False):\n"
            "  start = frame_offset\n"
            "  stop = frame_offset + num_frames if num_frames > 0 else None\n"
            "  data, sr = sf.read(uri, start=start, stop=stop, dtype='float32')\n"
            "  t = torch.from_numpy(data)\n"
            "  if channels_first and t.ndim == 2: t = t.T\n"
            "  elif t.ndim == 1: t = t.unsqueeze(0)\n"
            "  return t, sr\n"
            "def sf_save(uri, src, sample_rate, channels_first=True, **kwargs):\n"
            "  arr = src.detach().cpu().numpy() if isinstance(src, torch.Tensor) else src\n"
            "  if channels_first and arr.ndim == 2: arr = arr.T\n"
            "  sf.write(uri, arr, sample_rate)\n"
            "torchaudio.load = sf_load\n"
            "torchaudio.save = sf_save\n"
            "from demucs.separate import main\n"
            "main()\n"
        )
        cmd = [
            sys.executable, "-c", monkeypatch_code,
            "--two-stems", "vocals",
            "-d", device_arg,
            "-o", output_dir
        ]
        
        # If a local repository or model name is specified, pass it
        if model_path:
            if os.path.isdir(model_path):
                cmd += ["--repo", model_path]
            else:
                cmd += ["-n", model_path]
                
        cmd.append(audio_path)
        
        logger.debug("Executing demucs separation command", cmd=" ".join(cmd))
        
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True
            )
            logger.info("Demucs completed successfully")
        except subprocess.CalledProcessError as e:
            logger.error("Demucs separation failed", error=e.stderr, cmd=" ".join(cmd))
            raise RuntimeError(f"Demucs separation failed: {e.stderr}") from e
            
        # Scan output directory recursively to find the vocals and no_vocals wav files.
        # This decouples us from specific pretrained model naming folder structures (e.g. htdemucs).
        vocals_file = None
        bg_file = None
        
        for root, _, files in os.walk(output_dir):
            for f in files:
                if f == "vocals.wav":
                    vocals_file = os.path.join(root, f)
                elif f in ("no_vocals.wav", "accompaniment.wav", "background.wav"):
                    bg_file = os.path.join(root, f)
                    
        if not vocals_file or not bg_file:
            raise FileNotFoundError(
                f"Demucs outputs not found in {output_dir}. "
                f"vocals_found={vocals_file is not None}, bg_found={bg_file is not None}"
            )
            
        logger.debug("Separated stems located", vocals=vocals_file, background=bg_file)
        return {
            "vocals": vocals_file,
            "background": bg_file
        }
