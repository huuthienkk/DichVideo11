import json
import os
import re
import sys
import ctypes
from typing import Any, Dict, List, Optional
from common.models import SubtitleSegment, TranslationStyle
from common.logging import get_logger
from plugins.base import BaseTranslator
from plugins.registry import PluginRegistry

logger = get_logger("plugins.llama_translator")

# ─────────────────────────────────────────────────────────────────
# Unicode ranges for non-Vietnamese scripts — used for validation
# ─────────────────────────────────────────────────────────────────
_ARABIC_RE   = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_CHINESE_RE  = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")  # BMP CJK only
_JAPANESE_RE = re.compile(r"[\u3040-\u30FF\u31F0-\u31FF]")
_KOREAN_RE   = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF]")
_HEBREW_RE   = re.compile(r"[\u0590-\u05FF]")


def _has_wrong_script(text: str, target_code: str = "vi") -> bool:
    """Returns True if text contains characters from a non-target script."""
    if not text or not text.strip():
        return False
    if target_code == "vi":
        return bool(
            _ARABIC_RE.search(text)  or
            _CHINESE_RE.search(text) or
            _JAPANESE_RE.search(text) or
            _KOREAN_RE.search(text)  or
            _HEBREW_RE.search(text)
        )
    return False


def _is_copy_of_source(translated: str, source: str) -> bool:
    """
    Returns True if translated text is essentially the same as source —
    i.e. model just copied the input without translating.
    """
    t = translated.strip().lower()
    s = source.strip().lower()
    if not t or not s:
        return False
    if t == s:
        return True
    # More than 80% char overlap
    shorter = min(len(t), len(s))
    if shorter > 0 and sum(c in s for c in t[:shorter]) / shorter > 0.8:
        return True
    return False


# Regex to strip non-target script characters from mixed output
_STRIP_WRONG_SCRIPT_RE = re.compile(
    r"[\u4E00-\u9FFF"     # CJK Unified Ideographs
    r"\u3400-\u4DBF"      # CJK Extension A
    r"\u3040-\u30FF"      # Hiragana + Katakana
    r"\u31F0-\u31FF"      # Katakana Phonetic Extensions
    r"\uAC00-\uD7AF"      # Hangul Syllables
    r"\u1100-\u11FF"      # Hangul Jamo
    r"\u0600-\u06FF"      # Arabic
    r"\u0750-\u077F"      # Arabic Supplement
    r"\u0590-\u05FF]+"    # Hebrew
)


def _salvage_translation(text: str, source: str, tgt_code: str = "vi") -> Optional[str]:
    """
    When translation output contains a MIX of Vietnamese and source-language characters
    (e.g. 'Tôi sẽ cho陈时官陈时中 nhìn'), this function:
    1. Counts the ratio of wrong-script chars
    2. If mostly target-language (>55% non-CJK), strips wrong-script runs
    3. Returns cleaned text if meaningful (>=5 chars), else None

    Returns None if the text should be rejected and retried.
    """
    if not text or not text.strip():
        return None
    if not _has_wrong_script(text, tgt_code):
        return text   # already clean — no salvage needed
    if _is_copy_of_source(text, source):
        return None   # model just echoed input

    # Count wrong-script characters
    total_nonspace = max(1, len([c for c in text if not c.isspace()]))
    bad_chars = len(_STRIP_WRONG_SCRIPT_RE.findall(" ".join(text)))  # char-by-char
    # Recount properly
    bad_chars = sum(1 for c in text if _STRIP_WRONG_SCRIPT_RE.match(c))
    bad_ratio = bad_chars / total_nonspace

    # If >50% of non-space chars are wrong script → reject (model didn't really translate)
    if bad_ratio > 0.50:
        return None

    # Strip wrong-script runs, collapse whitespace
    cleaned = _STRIP_WRONG_SCRIPT_RE.sub(" ", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.!?;:")

    if len(cleaned) >= 3:
        logger.debug(f"Salvaged mixed output (bad_ratio={bad_ratio:.0%})")
        return cleaned
    return None



def load_llama_dlls():
    if sys.platform != "win32":
        return []
    import site
    site_dirs = []
    if hasattr(site, 'getsitepackages'):
        try:
            site_dirs.extend(site.getsitepackages())
        except Exception:
            pass
    if hasattr(site, 'getusersitepackages'):
        try:
            site_dirs.append(site.getusersitepackages())
        except Exception:
            pass
    for p in sys.path:
        if p and p not in site_dirs:
            site_dirs.append(p)

    nvidia_bin_dirs = []
    llama_lib_dir = None
    for base_dir in site_dirs:
        if not isinstance(base_dir, str) or not os.path.exists(base_dir):
            continue
        nvidia_root = os.path.join(base_dir, 'nvidia')
        if os.path.exists(nvidia_root):
            for sub in ['cuda_runtime', 'cublas', 'cuda_nvrtc']:
                bin_path = os.path.join(nvidia_root, sub, 'bin')
                if os.path.exists(bin_path):
                    nvidia_bin_dirs.append(bin_path)
        llama_root = os.path.join(base_dir, 'llama_cpp', 'lib')
        if os.path.exists(llama_root):
            llama_lib_dir = llama_root

    for d in nvidia_bin_dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if llama_lib_dir:
        for dll in ['ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll', 'ggml.dll', 'llama.dll']:
            dll_path = os.path.join(llama_lib_dir, dll)
            if os.path.exists(dll_path):
                try:
                    ctypes.CDLL(dll_path)
                except Exception as e:
                    logger.debug(f"Failed pre-loading DLL {dll}", error=str(e))
    return []


_dll_handlers = load_llama_dlls()


@PluginRegistry.register_translator()
class LlamaCppTranslator(BaseTranslator):
    """
    Offline translator using GGUF models via llama.cpp.
    Uses simple line-by-line format (not JSON) for better small-model compatibility.
    Includes wrong-script + copy-detection + per-segment fallback retry.
    """

    def __init__(self) -> None:
        self.model = None
        self.loaded_model_path = None

    @classmethod
    def get_name(cls) -> str:
        return "llama_cpp"

    @classmethod
    def get_description(cls) -> str:
        return "Offline translation using GGUF models via llama.cpp."

    _LANG_NAMES: Dict[str, str] = {
        "en": "English", "zh": "Chinese", "zh-cn": "Chinese (Simplified)",
        "zh-tw": "Chinese (Traditional)", "ja": "Japanese", "ko": "Korean",
        "fr": "French", "de": "German", "es": "Spanish", "ru": "Russian",
        "vi": "Vietnamese", "th": "Thai", "id": "Indonesian", "ar": "Arabic",
    }

    # ── System prompts ───────────────────────────────────────────
    def _system_prompt(self, src_name: str, tgt_name: str, strict: bool = False) -> str:
        base = (
            f"You are a professional translator. "
            f"Your ONLY job is to translate {src_name} text into {tgt_name}.\n"
            f"RULES:\n"
            f"1. Output ONLY the {tgt_name} translation. Do NOT write any explanations, notes, or commentary.\n"
            f"2. Output ONLY {tgt_name} written in the Latin alphabet with diacritics (e.g. ă, ơ, ư, đ, ề, ố).\n"
            f"3. NEVER include any {src_name} characters, CJK characters, or non-Latin script in your response. Every word must be translated.\n"
            f"4. Do NOT correct, rewrite, or discuss the source text. Do NOT explain your translation. Output ONLY the translated text.\n"
            f"5. Keep the translation natural and flow well in {tgt_name}.\n"
            f"6. Absolutely no conversational filler or intro/outro text.\n"
        )
        src_lower = src_name.lower()
        if "chinese" in src_lower:
            base += (
                f"\n[Chinese Instructions / 中文说明]:\n"
                f"1. 必须完全翻译成越南语（Vietnamese），只能输出拉丁字母和越南语声调符号（如 ă, ơ, ư, đ, ề, ố 等）。\n"
                f"2. 严禁在输出中保留 any 中文字符，所有汉字必须全部翻译成越南语，不得复制或残留中文原文。\n"
                f"3. 不要添加任何解释、注释、前缀或旁白，只需直接输出越南语译文。\n"
            )
        elif "japanese" in src_lower:
            base += (
                f"\n[Japanese Instructions / 日本語説明]:\n"
                f"1. すべてベトナム語（Vietnamese）に翻訳してください。出力はラテン文字とベトナム語の声調記号のみにしてください。\n"
                f"2. 出力に日本語や漢字、かな、カタカナを一切残さないでください。すべての単語を翻訳してください。\n"
                f"3. 解説や注釈、余計なテキストは一切出力せず、ベトナム語の翻訳のみを直接出力してください。\n"
            )
        elif "korean" in src_lower:
            base += (
                f"\n[Korean Instructions / 한국어 설명]:\n"
                f"1. 모든 텍스트를 베트남어(Vietnamese)로 번역하십시오. 라틴 문자와 베트남어 성조 기호만 출력하십시오.\n"
                f"2. 출력에 한국어 한글이나 한자를 절대 포함하지 마십시오. 모든 단어는 번역되어야 합니다.\n"
                f"3. 설명, 주석 또는 불필요한 텍스트를 출력하지 말고 베트남어 번역만 직접 출력하십시오.\n"
            )

        if strict:
            base += (
                f"\nWARNING: The previous attempt failed because it contained incorrect characters or explanations.\n"
                f"You MUST follow this format and output ONLY the {tgt_name} text (NO {src_name} characters, NO non-Latin script).\n"
            )
            if "chinese" in src_lower:
                base += (
                    f"警告：上一次尝试失败，因为输出中包含中文字符或保留了原文。请务必将所有内容全部翻译为越南语，绝不能保留任何汉字！\n"
                    f"EXAMPLES:\n"
                    f"  Source: '你好' -> Translation: 'Xin chào'\n"
                    f"  Source: '谢谢你' -> Translation: 'Cảm ơn bạn'\n"
                    f"  Source: '请坐' -> Translation: 'Mời ngồi'\n"
                )
            elif "japanese" in src_lower:
                base += (
                    f"警告：前回の試みは、出力に日本語の文字が含まれているか、原文が残っているため失敗しました。必ずすべてをベトナム語に翻訳し、日本語を一切残さないでください！\n"
                    f"EXAMPLES:\n"
                    f"  Source: 'ありがとう' -> Translation: 'Cảm ơn'\n"
                )
            elif "korean" in src_lower:
                base += (
                    f"경고: 이전 번역에 한국어 문자가 포함되어 있거나 원문이 그대로 남아있어 실패했습니다. 반드시 모든 내용을 베트남어로 번역하고 한국어를 전혀 남기지 마십시오!\n"
                    f"EXAMPLES:\n"
                    f"  Source: '감사합니다' -> Translation: 'Cảm ơn'\n"
                )
            elif "english" in src_lower:
                base += (
                    f"EXAMPLES:\n"
                    f"  Source: 'Hello' -> Translation: 'Xin chào'\n"
                    f"  Source: 'Thank you' -> Translation: 'Cảm ơn bạn'\n"
                    f"  Source: 'Please sit down' -> Translation: 'Mời ngồi'\n"
                )
            else:
                base += (
                    f"EXAMPLES:\n"
                    f"  Source: 'Hello' -> Translation: 'Xin chào'\n"
                )
        return base

    def _single_prompt(self, text: str, src_name: str) -> str:
        src_lower = src_name.lower()
        extra = ""
        if "chinese" in src_lower:
            extra = " (Do not output any Chinese characters / 不要输出中文字符)"
        elif "japanese" in src_lower:
            extra = " (Do not output any Japanese characters / 日本語の文字を出力しないでください)"
        elif "korean" in src_lower:
            extra = " (Do not output any Korean characters / 한국어 문자를 출력하지 마십시오)"

        return (
            f"Translate the following {src_name} text into Vietnamese.{extra} Do not explain or include the original text.\n"
            f"Source: {text}\n"
            f"Translation:"
        )

    def _batch_prompt(self, items: List[Dict], src_name: str) -> str:
        src_lower = src_name.lower()
        extra_rule = ""
        if "chinese" in src_lower:
            extra_rule = "- Do NOT include any Chinese characters (不要输出中文字符)."
        elif "japanese" in src_lower:
            extra_rule = "- Do NOT include any Japanese characters (日本語の文字を出力しないでください)."
        elif "korean" in src_lower:
            extra_rule = "- Do NOT include any Korean characters (한국어 문자를 출력하지 마십시오)."

        lines = [
            f"Translate the following {src_name} lines into Vietnamese.",
            "Rules for output:",
            "- Do NOT include any explanations, original text, or extra characters."
        ]
        if extra_rule:
            lines.append(extra_rule)
        lines.extend([
            "- Output only the translation for each line, using the format: LINE <id>: <Vietnamese text>",
            ""
        ])
        for item in items:
            lines.append(f"LINE {item['id']}: {item['text']}")
        lines.append("\nTranslations:")
        return "\n".join(lines)

    # ── Model loading ────────────────────────────────────────────
    def _load_model(self, model_path: str, config: Optional[Dict]) -> None:
        if self.model is not None and self.loaded_model_path == model_path:
            return
        logger.info("Loading llama.cpp GGUF model", model=model_path)
        from llama_cpp import Llama
        n_ctx = (config or {}).get("n_ctx", 2048)
        n_gpu_layers = (config or {}).get("n_gpu_layers", 0)
        logger.info("Llama config", n_ctx=n_ctx, n_gpu_layers=n_gpu_layers)
        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False
        )
        self.loaded_model_path = model_path

    # ── Low-level inference ──────────────────────────────────────
    def _call_completion(self, system: str, user: str, temperature: float = 0.1,
                         max_tokens: int = 512) -> Optional[str]:
        """Call the model and return the text response, or None on failure."""
        try:
            resp = self.model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp["choices"][0]["message"]["content"].strip()
            logger.debug("LLM response", preview=content[:200])
            return content
        except Exception as e:
            logger.error("LLM call failed", error=str(e))
            return None

    # ── Single-segment translation (reliable fallback) ───────────
    def _translate_single(self, seg: SubtitleSegment, src_name: str,
                          strict: bool = False, attempt: int = 0) -> str:
        """
        Translate one segment at a time.
        Uses a different prompt strategy for each attempt to break repetitive loops.
        """
        text = seg.text
        temperature = max(0.05, 0.20 - attempt * 0.05)

        # 4 different prompt strategies, cycling through attempts
        if attempt == 0:
            # Strategy 1: clean simple direct
            system = self._system_prompt(src_name, "Vietnamese", strict=False)
            user = self._single_prompt(text, src_name)

        elif attempt == 1:
            # Strategy 2: strict with examples
            system = self._system_prompt(src_name, "Vietnamese", strict=True)
            user = self._single_prompt(text, src_name)

        elif attempt == 2:
            # Strategy 3: Q&A style — completely different format
            system = "You are a translator. Answer only with the Vietnamese translation, nothing else."
            src_tag = "(不要输出中文字符, output Latin Vietnamese only)" if "chinese" in src_name.lower() else ""
            user = f"Q: What is the Vietnamese translation of this {src_name} text {src_tag}?\nText: {text}\nA (Vietnamese only):"

        else:
            # Strategy 4: Forced word-by-word style for stubborn segments
            system = (
                "You are an expert Vietnamese translator. "
                "The user will give you a non-Vietnamese sentence. "
                "You MUST reply with ONLY a Vietnamese translation using Latin alphabet. "
                "Do NOT include any Chinese, Japanese, Korean, Arabic characters. "
                "If you don't know a word, approximate it in Vietnamese pronunciation."
            )
            user = f"Translate to Vietnamese:\n{text}\nVietnamese:"

        raw = self._call_completion(system, user, temperature=temperature, max_tokens=250)
        if not raw:
            return ""

        # Clean common artifacts
        out = raw.strip()
        for prefix in ["Vietnamese:", "Vietnamese translation:", "Translation:",
                        "A (Vietnamese only):", "A:"]:
            if out.lower().startswith(prefix.lower()):
                out = out[len(prefix):].strip()
        # Take first meaningful line
        for line in out.split("\n"):
            line = line.strip()
            if line:
                out = line
                break

        return out


    # ── Batch translation ────────────────────────────────────────
    def _parse_batch_response(self, raw: str, expected_ids: List[int]) -> Dict[int, str]:
        """
        Parse line-by-line batch response:
        LINE 1: text
        LINE 2: text
        ...
        """
        result: Dict[int, str] = {}
        pattern = re.compile(r"LINE\s+(\d+)\s*:\s*(.+)", re.IGNORECASE)
        for line in raw.split("\n"):
            m = pattern.match(line.strip())
            if m:
                seg_id = int(m.group(1))
                text = m.group(2).strip()
                if seg_id in expected_ids:
                    result[seg_id] = text
        return result

    def _translate_batch(self, batch: List[SubtitleSegment], src_name: str,
                         strict: bool = False, attempt: int = 0) -> Dict[int, str]:
        """Attempt batch translation, return {seg_id: translated_text}."""
        system = self._system_prompt(src_name, "Vietnamese", strict=strict)
        items  = [{"id": seg.index, "text": seg.text} for seg in batch]
        user   = self._batch_prompt(items, src_name)
        temperature = max(0.05, 0.1 - attempt * 0.05)
        max_tokens = min(1024, len(batch) * 120)

        raw = self._call_completion(system, user, temperature=temperature, max_tokens=max_tokens)
        if not raw:
            return {}

        expected_ids = [seg.index for seg in batch]
        return self._parse_batch_response(raw, expected_ids)

    # ── Validation + Salvage ─────────────────────────────────────
    def _check_translation(self, translated: str, source: str,
                           tgt_code: str = "vi") -> tuple:
        """
        Validate a translation candidate.
        Returns (is_good: bool, final_text: str).

        Priority:
          1. Empty / copy → bad, no salvage
          2. No wrong script → good as-is
          3. Mixed (mostly target language) → salvage by stripping CJK chars
          4. Mostly wrong script → bad, retry
        """
        if not translated or not translated.strip():
            return False, ""
        if _is_copy_of_source(translated, source):
            return False, ""
        if not _has_wrong_script(translated, tgt_code):
            return True, translated   # clean translation

        # Mixed output — try to salvage
        salvaged = _salvage_translation(translated, source, tgt_code)
        if salvaged:
            return True, salvaged
        return False, ""

    def _is_bad_translation(self, translated: str, source: str, tgt_code: str = "vi") -> bool:
        """Backward-compat wrapper — returns True if translation cannot be used."""
        good, _ = self._check_translation(translated, source, tgt_code)
        return not good


    # ── Main translate() ─────────────────────────────────────────
    def translate(
        self,
        segments: List[SubtitleSegment],
        style: TranslationStyle,
        model_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> List[SubtitleSegment]:
        if not segments:
            return []
        if not model_path:
            raise ValueError("A GGUF model path must be specified for LlamaCppTranslator.")

        self._load_model(model_path, config)

        cfg = config or {}
        src_code = cfg.get("source_language")
        tgt_code = cfg.get("target_language", "vi")
        src_name = self._LANG_NAMES.get(src_code or "", src_code or "the source language")
        tgt_name = self._LANG_NAMES.get(tgt_code, tgt_code)

        # Small batch size — more reliable for small models
        batch_size = 5
        final_results: Dict[int, str] = {}

        for i in range(0, len(segments), batch_size):
            batch = segments[i: i + batch_size]
            batch_num = i // batch_size + 1
            logger.info(f"Translating batch {batch_num} ({len(batch)} segments)")

            # ── Step 1: Try batch translation ────────────────────
            trans_map: Dict[int, str] = {}
            for attempt in range(2):
                result = self._translate_batch(batch, src_name, strict=(attempt > 0), attempt=attempt)
                newly_good = {}
                for k, v in result.items():
                    src_text = next((s.text for s in batch if s.index == k), "")
                    good, cleaned = self._check_translation(v, src_text, tgt_code)
                    if good:
                        newly_good[k] = cleaned
                trans_map.update(newly_good)

                missing = [s for s in batch if s.index not in trans_map]
                if not missing:
                    break
                logger.warning(
                    f"Batch {batch_num} attempt {attempt+1}: "
                    f"{len(missing)} segments still bad/missing, retrying..."
                )

            # ── Step 2: Per-segment fallback for remaining ────────
            still_missing = [s for s in batch if s.index not in trans_map]
            if still_missing:
                logger.info(f"Falling back to per-segment for {len(still_missing)} segments")
                for seg in still_missing:
                    best = ""
                    seen_outputs: set = set()
                    for attempt in range(4):  # 4 strategies
                        candidate = self._translate_single(
                            seg, src_name, strict=(attempt > 0), attempt=attempt
                        )

                        # Detect repeated identical output → stop wasting cycles
                        if candidate in seen_outputs:
                            logger.warning(
                                f"Seg {seg.index} attempt {attempt+1}: "
                                f"model repeated same output, skipping further retries"
                            )
                            break
                        seen_outputs.add(candidate)

                        good, cleaned = self._check_translation(candidate, seg.text, tgt_code)
                        if good:
                            best = cleaned
                            break
                        logger.warning(
                            f"Single attempt {attempt+1}/4 for seg {seg.index} "
                            f"bad (len={len(candidate)})"
                        )

                    # ── Step 3: Force-salvage from best available candidate ──
                    if not best and seen_outputs:
                        # Try to salvage the best candidate we've seen,
                        # even if it has >50% CJK — better than "(không dịch được)"
                        for prev_output in seen_outputs:
                            if prev_output:
                                forced = _STRIP_WRONG_SCRIPT_RE.sub(" ", prev_output)
                                forced = re.sub(r"\s{2,}", " ", forced).strip(" ,.!?;:")
                                if len(forced) >= 3 and not _is_copy_of_source(forced, seg.text):
                                    best = forced
                                    logger.info(
                                        f"Force-salvaged seg {seg.index}: "
                                        f"stripped CJK from partial output"
                                    )
                                    break

                    if best:
                        trans_map[seg.index] = best
                    else:
                        logger.error(
                            f"All attempts failed for segment {seg.index}, "
                            f"using placeholder."
                        )
                        trans_map[seg.index] = "(không dịch được)"



            final_results.update(trans_map)

        # ── Reconstruct segment list ──────────────────────────────
        translated: List[SubtitleSegment] = []
        for seg in segments:
            translated_text = final_results.get(seg.index, "(không dịch được)")
            translated.append(SubtitleSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                translated_text=translated_text,
            ))

        logger.info("Translation completed", total=len(translated))
        return translated

    def close(self) -> None:
        logger.debug("Releasing llama.cpp model")
        self.model = None
        self.loaded_model_path = None
