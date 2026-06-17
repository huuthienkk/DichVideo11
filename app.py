import streamlit as st
import os
import glob
import tempfile
import time
from common.models import JobConfig, TimelineMode, TranslationStyle
from cache.manager import CacheManager
from pipeline.model_manager import ModelManager
from pipeline.runner import PipelineRunner
from pipeline.subtitle_renderer import SubtitleStyle, save_ass, burn_subtitles


# ──────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="DichVideo Studio", page_icon="🎬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    font-family: 'Outfit', sans-serif;
    background-color: #0b0c10;
    color: #c5c6c7;
}
.main-title {
    font-weight: 800; font-size: 3rem;
    background: linear-gradient(45deg, #66fcf1, #45a29e);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem; text-align: center;
}
.subtitle {
    font-size: 1.1rem; color: #858585;
    margin-bottom: 1.5rem; text-align: center;
}
.badge {
    display: inline-block;
    background: linear-gradient(45deg, #1f2833, #0d1117);
    border: 1px solid #45a29e; border-radius: 20px;
    padding: 0.25rem 0.9rem; font-size: 0.85rem; color: #66fcf1; margin: 0.15rem;
}
.model-card {
    background: #1f2833;
    border: 1px solid #2a3a4a;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.5rem;
}
.model-card-title { font-weight: 600; color: #66fcf1; font-size: 1rem; }
.model-card-desc  { color: #858585; font-size: 0.85rem; margin-top: 0.2rem; }
.stButton>button {
    background: linear-gradient(45deg, #66fcf1, #45a29e) !important;
    color: #0b0c10 !important; font-weight: 700 !important;
    border: none !important; border-radius: 8px !important;
    padding: 0.65rem 2rem !important; transition: all 0.25s ease !important;
}
.stButton>button:hover {
    box-shadow: 0 0 18px #66fcf1aa !important;
    transform: translateY(-2px) !important;
}
section[data-testid="stSidebar"] { background-color: #0d1117; }
.stTabs [data-baseweb="tab-list"] { background-color: #1f2833; border-radius: 10px; }
.stTabs [data-baseweb="tab"] { color: #c5c6c7; }
.stTabs [aria-selected="true"] { color: #66fcf1 !important; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-title">🎬 DichVideo Studio</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Tự động nhận diện ngôn ngữ &amp; dịch sang tiếng Việt — '
    'hỗ trợ tiếng Trung, Anh, Nhật, Hàn và nhiều ngôn ngữ khác</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<div style="text-align:center;margin-bottom:1.5rem;">'
    '<span class="badge">🇨🇳 Trung</span><span class="badge">🇺🇸 Anh</span>'
    '<span class="badge">🇯🇵 Nhật</span><span class="badge">🇰🇷 Hàn</span>'
    '<span class="badge">🇫🇷 Pháp</span><span class="badge">🇩🇪 Đức</span>'
    '<span class="badge">+ nhiều hơn</span>'
    '</div>',
    unsafe_allow_html=True
)

# ──────────────────────────────────────────────────────────────
# Helper: scan available local models
# ──────────────────────────────────────────────────────────────
MODELS_DIR = os.path.abspath("models")

import re as _re
_SHARD_RE = _re.compile(r"-(\d+)-of-(\d+)\.gguf$", _re.IGNORECASE)

def scan_gguf_models() -> dict[str, str]:
    """
    Return {display_name: abs_path} for loadable .gguf files under models/.
    For sharded models (e.g. *-00001-of-00002.gguf), only the FIRST shard
    is shown (llama.cpp loads all shards automatically from the first one).
    Non-first shards are hidden to prevent user confusion.
    """
    pattern = os.path.join(MODELS_DIR, "**", "*.gguf")
    files = glob.glob(pattern, recursive=True)
    result = {}
    for f in sorted(files):
        basename = os.path.basename(f)
        m = _SHARD_RE.search(basename)
        if m:
            shard_num  = int(m.group(1))
            total_shards = int(m.group(2))
            if shard_num != 1:
                continue   # skip non-first shards — user cannot load them directly
            # For first shard, compute total size across all parts
            shard_dir = os.path.dirname(f)
            stem = basename[:m.start()]           # e.g. "qwen2.5-7b-instruct-q4_k_m"
            total_mb = sum(
                os.path.getsize(sf) / 1024 / 1024
                for sf in glob.glob(os.path.join(shard_dir, f"{stem}*.gguf"))
            )
            label = f"{stem} [{total_shards} shards, {total_mb:.0f} MB total]"
        else:
            size_mb = os.path.getsize(f) / 1024 / 1024
            label = f"{basename} ({size_mb:.0f} MB)"
        result[label] = f
    return result

def scan_whisper_models() -> dict[str, str]:
    """Return {display_name: abs_path} for all faster-whisper model dirs under models/."""
    result = {}
    for name in os.listdir(MODELS_DIR):
        candidate = os.path.join(MODELS_DIR, name)
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "model.bin")):
            result[name] = candidate
    return result

def scan_piper_models() -> dict[str, str]:
    """Return {display_name: abs_path} for all piper .onnx files under models/tts/."""
    tts_dir = os.path.join(MODELS_DIR, "tts")
    result = {}
    if not os.path.exists(tts_dir):
        return result
    for f in sorted(os.listdir(tts_dir)):
        if f.endswith(".onnx"):
            size_mb = os.path.getsize(os.path.join(tts_dir, f)) / 1024 / 1024
            label = f"{f} ({size_mb:.0f} MB)"
            result[label] = os.path.join(tts_dir, f)
    return result

# ──────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────
whisper_path_default    = os.path.join(MODELS_DIR, "whisper-small")
translator_path_default = os.path.join(MODELS_DIR, "translator", "qwen2.5-7b-instruct-q3_k_m.gguf")

chosen_whisper_path = whisper_path_default
chosen_translator_path = translator_path_default
n_gpu_layers = 28
n_ctx = 2048
chosen_tts_plugin = "edge_tts"
chosen_tts_path = ""

core_models_exist = (
    os.path.exists(whisper_path_default)
    and os.path.exists(translator_path_default)
)

# ──────────────────────────────────────────────────────────────
# Sidebar — System Status
# ──────────────────────────────────────────────────────────────
st.sidebar.markdown("### 🛠️ Trạng thái Mô hình")

whisper_ok = os.path.exists(whisper_path_default)
translator_ok = os.path.exists(translator_path_default)

if whisper_ok:
    st.sidebar.success("✅ Whisper Small (Nhận diện giọng)")
else:
    st.sidebar.error("❌ Chưa có Whisper Small")

if translator_ok:
    st.sidebar.success("✅ Qwen 2.5 7B Q3 (Dịch thuật)")
else:
    st.sidebar.error("❌ Chưa có Qwen 2.5 7B Q3")

if not (whisper_ok and translator_ok):
    if st.sidebar.button("⬇️ Tải bộ mô hình lồng tiếng"):
        with st.status("Đang tải mô hình từ Hugging Face...", expanded=True) as dl_status:
            from pipeline.download_manager import ModelDownloadManager
            mgr = ModelDownloadManager(base_models_dir="models")
            if not whisper_ok:
                st.write("📥 Đang tải Whisper Small (~465 MB)...")
                mgr.download_whisper_small()
            if not translator_ok:
                st.write("📥 Đang tải Qwen 2.5 7B Q3 (~3.2 GB)...")
                mgr.download_qwen_7b_translator()
            dl_status.update(label="✅ Tải xong mô hình!", state="complete")
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 🌐 Cấu hình Combo Vàng")
st.sidebar.info(
    "**Nhận diện (ASR):** Whisper Small\n\n"
    "**Dịch thuật (LLM):** Qwen 2.5 7B Q3 (GPU Offload: 28 layers)\n\n"
    "**Lồng tiếng (TTS):** Edge TTS (Microsoft Neural)"
)

# ──────────────────────────────────────────────────────────────
# Main Tabs: Upload · Settings · Run
# ──────────────────────────────────────────────────────────────
tab_upload, tab_settings, tab_run = st.tabs([
    "📥 Video", "⚙️ Cài đặt", "🚀 Dịch"
])

# ── TAB 1: Upload ─────────────────────────────────────────────
with tab_upload:
    st.markdown("### 🎬 Chọn Chế Độ Dịch Video")
    app_mode = st.radio(
        "Chế độ dịch:",
        options=["Dịch một video", "Dịch hàng loạt video trong thư mục"],
        index=0,
        key="app_mode_sel"
    )
    
    if app_mode == "Dịch một video":
        st.markdown("---")
        st.markdown("#### Tải video lên")
        uploaded_file = st.file_uploader(
            "Chọn video (.mp4, .mkv, .avi, .mov)",
            type=["mp4", "mkv", "avi", "mov"],
            key="video_upload"
        )
        if uploaded_file:
            st.video(uploaded_file)
            st.caption(f"📁 **{uploaded_file.name}** — {uploaded_file.size/1024/1024:.1f} MB")
    else:
        st.markdown("---")
        st.markdown("#### Cấu hình thư mục dịch hàng loạt")
        input_folder = st.text_input(
            "Đường dẫn thư mục chứa video gốc (Input Folder):",
            placeholder="Ví dụ: D:\\Videos\\TiengAnh",
            key="input_folder_path"
        )
        output_folder = st.text_input(
            "Đường dẫn thư mục lưu kết quả (Output Folder):",
            placeholder="Ví dụ: D:\\Videos\\DaDich",
            key="output_folder_path"
        )
        skip_existing = st.checkbox("Bỏ qua các video đã dịch trước đó (đã có sẵn trong thư mục đầu ra)", value=True, key="batch_skip_existing")
        
        video_extensions = (".mp4", ".mkv", ".avi", ".mov")
        
        if input_folder:
            if os.path.exists(input_folder) and os.path.isdir(input_folder):
                detected_videos = [
                    f for f in os.listdir(input_folder)
                    if f.lower().endswith(video_extensions)
                ]
                if detected_videos:
                    st.success(f"✅ Phát hiện **{len(detected_videos)}** video hợp lệ trong thư mục:")
                    for idx, vid in enumerate(detected_videos, 1):
                        vid_path = os.path.join(input_folder, vid)
                        size_mb = os.path.getsize(vid_path) / 1024 / 1024
                        st.markdown(f"  {idx}. 📄 `{vid}` (~{size_mb:.1f} MB)")
                else:
                    st.warning("⚠️ Không tìm thấy video hợp lệ (.mp4, .mkv, .avi, .mov) trong thư mục này.")
            else:
                st.error("❌ Đường dẫn thư mục gốc không tồn tại hoặc không phải là thư mục.")


# ── TAB 2: Settings ───────────────────────────────────────────
with tab_settings:
    st.markdown("### ⚙️ Cài đặt Giọng đọc & Phụ đề")

    # ── Voice settings (TTS Engine Choice) ────────────────────
    st.markdown("#### 🎙️ Động cơ Lồng tiếng (TTS)")
    tts_engine = st.radio(
        "Chọn động cơ lồng tiếng:",
        options=[
            "Trực tuyến (Microsoft Edge TTS - Giọng hay, cần kết nối mạng)",
            "Ngoại tuyến (Piper TTS - Chạy offline 100%, không cần mạng)"
        ],
        index=0,
        key="tts_engine_sel",
        help="Chọn sử dụng Microsoft Edge TTS (cần kết nối Internet) hoặc Piper TTS chạy hoàn toàn Offline."
    )

    if tts_engine.startswith("Trực tuyến"):
        st.markdown("##### 🌐 Cấu hình Microsoft Edge TTS")
        edge_voice_options = {
            "👨 Nam Minh (Giọng Nam miền Bắc)": "vi-VN-NamMinhNeural",
            "👩 Hoài My (Giọng Nữ miền Nam)":  "vi-VN-HoaiMyNeural",
        }
        chosen_edge_label = st.selectbox(
            "Chọn giọng lồng tiếng:",
            options=list(edge_voice_options.keys()),
            key="edge_voice_sel"
        )
        edge_voice = edge_voice_options[chosen_edge_label]

        edge_rate = st.select_slider(
            "Tốc độ đọc (mặc định +0%):",
            options=["-30%", "-20%", "-10%", "+0%", "+10%", "+20%", "+30%"],
            value="+0%",
            key="edge_rate_slider",
            help="Điều chỉnh tốc độ nói của giọng đọc AI."
        )
        tts_config_extra = {"voice": edge_voice, "rate": edge_rate}
    else:
        st.markdown("##### 🔌 Cấu hình Piper TTS (Ngoại tuyến)")
        piper_models = scan_piper_models()
        if not piper_models:
            st.warning("⚠️ Không tìm thấy mô hình Piper nào trong thư mục `models/tts/`!")
            if st.button("📥 Tải mô hình Piper vi_VN-vais1000-medium (Khuyên dùng - ~60 MB)"):
                with st.status("Đang tải mô hình Piper từ Hugging Face...", expanded=True) as dl_status:
                    from pipeline.download_manager import ModelDownloadManager
                    mgr = ModelDownloadManager(base_models_dir="models")
                    st.write("📥 Đang tải vi_VN-vais1000-medium.onnx và tệp cấu hình .json...")
                    mgr.download_piper_vais1000_medium()
                    dl_status.update(label="✅ Tải xong mô hình Piper!", state="complete")
                st.rerun()
        else:
            chosen_piper_label = st.selectbox(
                "Chọn mô hình Piper (offline):",
                options=list(piper_models.keys()),
                key="piper_model_sel"
            )
            piper_model_path = piper_models[chosen_piper_label]

            piper_speed = st.slider(
                "Tốc độ đọc (mặc định 1.0x):",
                min_value=0.7, max_value=1.5, value=1.0, step=0.05,
                key="piper_speed_slider",
                help="Điều chỉnh tốc độ nói của Piper. Lớn hơn 1.0 là nói nhanh hơn, nhỏ hơn 1.0 là nói chậm hơn."
            )

    st.markdown("---")

    # ── Timeline & Style ─────────────────────────────────────
    st.markdown("#### 🎞️ Đồng bộ & Phụ đề")

    mode = st.selectbox(
        "Chế độ khớp mốc thời gian:",
        options=["original_sync", "sequential"],
        format_func=lambda x: (
            "Original Sync — Tăng tốc giọng để khớp đúng thời gian gốc (khuyến nghị)"
            if x == "original_sync"
            else "Sequential — Kéo dài video nếu câu dịch dài hơn"
        ),
        key="timeline_mode"
    )

    style = st.selectbox(
        "Phong cách dịch:",
        options=["faithful", "natural", "dub"],
        format_func=lambda x: {
            "faithful": "Faithful — Dịch sát nghĩa gốc",
            "natural":  "Natural  — Dịch tự nhiên, thuần Việt",
            "dub":      "Dub      — Tối ưu cho lồng tiếng nói",
        }[x],
        key="trans_style"
    )

    speed_limit_default = st.slider(
        "Giới hạn tốc độ thường (speed_limit_default):",
        min_value=1.0, max_value=2.0, value=1.5, step=0.05,
        help="Câu dịch dài hơn gốc tới mức này sẽ được tăng tốc bình thường."
    )
    speed_limit_max = st.slider(
        "Giới hạn tốc độ tối đa (speed_limit_max):",
        min_value=1.0, max_value=3.0, value=2.0, step=0.1,
        help="Nếu câu quá dài, tăng tốc tối đa đến mức này rồi để video dài hơn một chút."
    )

    sub_position = st.selectbox(
        "Vị trí phụ đề trong video:",
        options=["None (không hiện)", "Bottom Center (dưới giữa)", "Top Center (trên giữa)", "Middle Center (giữa màn hình)"],
        key="sub_pos"
    )
    subtitle_align = {
        "None (không hiện)": 0,
        "Bottom Center (dưới giữa)": 2,
        "Top Center (trên giữa)": 6,
        "Middle Center (giữa màn hình)": 10,
    }[sub_position]

# ── TAB 3: Run ────────────────────────────────────────────────
with tab_run:
    st.markdown("### 🚀 Bắt đầu Dịch Video")

    # Read selected voice config safely
    tts_engine_choice = st.session_state.get("tts_engine_sel", "Trực tuyến (Microsoft Edge TTS - Giọng hay, cần mạng)")
    if tts_engine_choice.startswith("Trực tuyến"):
        chosen_tts_plugin = "edge_tts"
        edge_voice_options = {
            "👨 Nam Minh (Giọng Nam miền Bắc)": "vi-VN-NamMinhNeural",
            "👩 Hoài My (Giọng Nữ miền Nam)":  "vi-VN-HoaiMyNeural",
        }
        sel_label = st.session_state.get("edge_voice_sel", list(edge_voice_options.keys())[0])
        edge_voice = edge_voice_options.get(sel_label, "vi-VN-NamMinhNeural")
        edge_rate = st.session_state.get("edge_rate_slider", "+0%")
        tts_config_extra = {"voice": edge_voice, "rate": edge_rate}
        chosen_tts_path = ""
    else:
        chosen_tts_plugin = "piper"
        piper_models = scan_piper_models()
        if piper_models:
            sel_label = st.session_state.get("piper_model_sel", list(piper_models.keys())[0])
            chosen_tts_path = piper_models.get(sel_label, "")
        else:
            chosen_tts_path = ""
        
        piper_speed = st.session_state.get("piper_speed_slider", 1.0)
        # map speed (e.g. 1.2x speed -> length_scale = 1.0 / 1.2 = 0.83)
        length_scale = round(1.0 / piper_speed, 2) if piper_speed > 0 else 1.0
        tts_config_extra = {"length_scale": length_scale}

    # Resolve parameters for displaying summary
    app_mode = st.session_state.get("app_mode_sel", "Dịch một video")
    uploaded_file = st.session_state.get("video_upload", None)
    input_folder = st.session_state.get("input_folder_path", "")
    output_folder = st.session_state.get("output_folder_path", "")
    
    video_extensions = (".mp4", ".mkv", ".avi", ".mov")
    detected_videos = []
    if app_mode == "Dịch hàng loạt video trong thư mục" and input_folder and os.path.isdir(input_folder):
        detected_videos = [
            f for f in os.listdir(input_folder)
            if f.lower().endswith(video_extensions)
        ]

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        if app_mode == "Dịch một video":
            st.markdown("**Video đã chọn:**")
            if uploaded_file:
                st.success(f"✅ {uploaded_file.name}")
            else:
                st.warning("⚠️ Chưa chọn video (vào tab Video)")
        else:
            st.markdown("**Cấu hình dịch hàng loạt:**")
            if input_folder and os.path.exists(input_folder) and os.path.isdir(input_folder):
                if detected_videos:
                    st.success(f"✅ Thư mục nguồn: `{input_folder}` ({len(detected_videos)} video)")
                else:
                    st.warning(f"⚠️ Thư mục nguồn: `{input_folder}` (0 video hợp lệ)")
            else:
                st.error("❌ Thư mục nguồn không hợp lệ hoặc trống!")
            
            if output_folder:
                st.info(f"📁 Thư mục lưu kết quả: `{output_folder}`")
            else:
                st.error("❌ Chưa chỉ định thư mục lưu kết quả!")

        st.markdown("**Mô hình Whisper:**")
        st.code("Whisper Small (Local)")

        st.markdown("**Engine TTS:**")
        if chosen_tts_plugin == "edge_tts":
            st.code(f"Edge TTS — {edge_voice} (Tốc độ: {edge_rate})")
        else:
            model_name = os.path.basename(chosen_tts_path) if chosen_tts_path else "N/A"
            speed_val = st.session_state.get("piper_speed_slider", 1.0)
            st.code(f"Piper TTS — {model_name} (Tốc độ: {speed_val}x, length_scale={tts_config_extra['length_scale']})")

    with col_cfg2:
        st.markdown("**Mô hình Dịch (GGUF):**")
        st.code("Qwen 2.5 7B Q3 (GPU Accelerated)")

        st.markdown("**GPU layers / Context:**")
        st.code("n_gpu_layers=28  |  n_ctx=2048")

        st.markdown("**Timeline mode:**")
        st.code(st.session_state.get("timeline_mode", "original_sync"))

    st.markdown("")
    translate_btn = st.button("🚀 Bắt đầu Dịch & Lồng tiếng", use_container_width=True)

    # ── Execution ─────────────────────────────────────────────
    if translate_btn:
        _can_proceed = True

        if app_mode == "Dịch một video":
            if not uploaded_file:
                st.error("❌ Chưa chọn video! Vào tab **Video** để tải lên trước.")
                _can_proceed = False
        else:
            if not input_folder or not os.path.exists(input_folder) or not os.path.isdir(input_folder):
                st.error("❌ Thư mục nguồn không hợp lệ hoặc không tồn tại! Vui lòng cấu hình ở tab **Video**.")
                _can_proceed = False
            elif not detected_videos:
                st.error("❌ Không tìm thấy video hợp lệ nào trong thư mục nguồn!")
                _can_proceed = False
            elif not output_folder:
                st.error("❌ Chưa chỉ định thư mục lưu kết quả!")
                _can_proceed = False

        if _can_proceed and chosen_tts_plugin == "piper" and not os.path.exists(chosen_tts_path):
            st.error("❌ Thiếu mô hình TTS Piper! Tải trong tab **⚙️ Cài đặt**.")
            _can_proceed = False
        elif _can_proceed and chosen_tts_plugin == "edge_tts":
            try:
                import edge_tts as _et_check  # noqa: F401
            except ImportError:
                st.error("❌ edge-tts chưa được cài đặt! Chạy: `pip install edge-tts`")
                _can_proceed = False

        if _can_proceed:
            import shutil  # Import explicitly for copying results
            
            if app_mode == "Dịch một video":
                st.session_state["_result_mode"] = "single"
                temp_dir = tempfile.mkdtemp()
                ext = os.path.splitext(uploaded_file.name)[1]
                input_video_path = os.path.join(temp_dir, "input_video" + ext)
                with open(input_video_path, "wb") as f:
                    f.write(uploaded_file.read())

                output_dir = os.path.join(temp_dir, "output")
                os.makedirs(output_dir, exist_ok=True)

                # Build llama config
                llama_config = {
                    "n_gpu_layers": n_gpu_layers,
                    "n_ctx": n_ctx,
                }

                # Build TTS config
                final_tts_config = dict(tts_config_extra)

                # Read settings from session state
                mode_val = st.session_state.get("timeline_mode", "original_sync")
                style_val = st.session_state.get("trans_style", "faithful")
                speed_limit_default_val = st.session_state.get("speed_limit_default", 1.5)
                speed_limit_max_val = st.session_state.get("speed_limit_max", 2.0)
                sub_pos_val = st.session_state.get("sub_pos", "None (không hiện)")
                subtitle_align_val = {
                    "None (không hiện)": 0,
                    "Bottom Center (dưới giữa)": 2,
                    "Top Center (trên giữa)": 6,
                    "Middle Center (giữa màn hình)": 10,
                }.get(sub_pos_val, 0)

                config = JobConfig(
                    video_path=input_video_path,
                    output_dir=output_dir,
                    timeline_mode=TimelineMode(mode_val),
                    translation_style=TranslationStyle(style_val),
                    asr_plugin="faster_whisper",
                    translator_plugin="llama_cpp",
                    tts_plugin=chosen_tts_plugin,
                    separator_plugin="demucs",
                    source_language=None,       # auto-detect
                    target_language="vi",       # always Vietnamese
                    speed_limit_default=speed_limit_default_val,
                    speed_limit_max=speed_limit_max_val,
                    model_paths={
                        "asr":        chosen_whisper_path,
                        "translator": chosen_translator_path,
                        "tts":        chosen_tts_path,
                    },
                    subtitle_align=subtitle_align_val,
                )

                cache_manager = CacheManager(os.path.join(output_dir, ".cache"))
                model_manager = ModelManager()
                runner = PipelineRunner(
                    config=config,
                    cache_manager=cache_manager,
                    model_manager=model_manager,
                )

                # Inject llama_config + tts_config into runner
                runner._llama_config = llama_config
                runner._tts_config = final_tts_config

                st.markdown("### 📊 Tiến trình xử lý")
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                stage_labels = {
                    "audio_extraction":  "🔊 Trích xuất âm thanh",
                    "voice_separation":  "🎵 Tách giọng & nhạc nền (Demucs)",
                    "asr":               "🎙️ Nhận diện giọng nói tự động (Whisper)",
                    "translation":       "🧠 Dịch thuật sang tiếng Việt (LLM)",
                    "tts":               "🔈 Tổng hợp giọng đọc tiếng Việt (TTS)",
                    "timeline_build":    "⏱️ Căn chỉnh mốc thời gian",
                    "audio_mixing":      "🎚️ Trộn âm thanh",
                    "render":            "🎬 Xuất video cuối cùng",
                    "completed":         "✅ Hoàn thành!",
                }

                def on_progress(stage: str, progress: float) -> None:
                    label = stage_labels.get(stage, stage)
                    progress_bar.progress(min(progress / 100.0, 1.0))
                    status_text.markdown(f"**{label}** — {progress:.0f}%")

                t0 = time.perf_counter()
                try:
                    with st.spinner("Đang xử lý video, vui lòng chờ..."):
                        output_video_path = runner.run(progress_callback=on_progress)

                    elapsed = time.perf_counter() - t0
                    st.success(f"🎉 Hoàn thành trong **{elapsed:.1f} giây**!")

                    # Result
                    st.markdown("### 🎬 Video Đã Dịch")
                    with open(output_video_path, "rb") as f:
                        output_bytes = f.read()

                    st.video(output_bytes)

                    dl_col1, dl_col2 = st.columns(2)
                    with dl_col1:
                        st.download_button(
                            label="📥 Tải video lồng tiếng (.mp4)",
                            data=output_bytes,
                            file_name="dubbed_" + os.path.splitext(uploaded_file.name)[0] + ".mp4",
                            mime="video/mp4",
                            use_container_width=True,
                        )
                    with dl_col2:
                        srt_path_out = os.path.join(output_dir, "subtitles.srt")
                        if os.path.exists(srt_path_out):
                            with open(srt_path_out, "r", encoding="utf-8") as f:
                                srt_content = f.read()
                            st.download_button(
                                label="📄 Tải phụ đề tiếng Việt (.srt)",
                                data=srt_content,
                                file_name="subtitles_vi.srt",
                                mime="text/plain",
                                use_container_width=True,
                            )

                    # Save key results to session_state for subtitle editor
                    raw_segs = runner.state.get("stage_data", {}).get("translation", {}).get("translated_segments", [])
                    from common.models import SubtitleSegment
                    segments = [SubtitleSegment(**s) if isinstance(s, dict) else s for s in raw_segs]

                    st.session_state["_result_video_path"]   = output_video_path
                    st.session_state["_result_output_dir"]   = output_dir
                    st.session_state["_result_segments"]     = segments
                    st.session_state["_result_video_name"]   = os.path.splitext(uploaded_file.name)[0]
                    # Clear any previously burned subtitle video
                    st.session_state.pop("_subtitled_video_path", None)

                except Exception as e:
                    st.error(f"❌ Lỗi trong quá trình xử lý: {str(e)}")
                    with st.expander("Chi tiết lỗi"):
                        st.exception(e)
            else:
                st.session_state["_result_mode"] = "batch"
                os.makedirs(output_folder, exist_ok=True)
                
                st.markdown("### 📊 Tiến trình dịch hàng loạt")
                batch_progress_bar = st.progress(0.0)
                batch_status_text = st.empty()
                
                detail_progress_bar = st.progress(0.0)
                detail_status_text = st.empty()
                
                log_area = st.empty()
                log_messages = []
                
                success_count = 0
                failed_videos = []
                
                total_videos = len(detected_videos)
                skip_flag = st.session_state.get("batch_skip_existing", True)
                
                for idx, vid_name in enumerate(detected_videos):
                    overall_pct = idx / total_videos
                    batch_progress_bar.progress(overall_pct)
                    batch_status_text.markdown(f"**Tổng quan:** Đang xử lý video {idx+1}/{total_videos}: `{vid_name}`")
                    
                    base_no_ext = os.path.splitext(vid_name)[0]
                    dest_video_path = os.path.join(output_folder, f"translated_{base_no_ext}.mp4")
                    
                    if skip_flag and os.path.exists(dest_video_path):
                        log_messages.append(f"⏭️ **[{idx+1}/{total_videos}]** Bỏ qua `{vid_name}` (Đã có sẵn video đầu ra).")
                        log_area.markdown("\n".join(log_messages))
                        success_count += 1
                        continue
                        
                    vid_path = os.path.join(input_folder, vid_name)
                    log_messages.append(f"🔄 **[{idx+1}/{total_videos}]** Bắt đầu dịch `{vid_name}`...")
                    log_area.markdown("\n".join(log_messages))
                    
                    # Create temporary workspace for this video's run
                    temp_dir = tempfile.mkdtemp()
                    output_dir = os.path.join(temp_dir, "output")
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # Build llama config
                    llama_config = {
                        "n_gpu_layers": n_gpu_layers,
                        "n_ctx": n_ctx,
                    }
                    
                    # Build TTS config
                    final_tts_config = dict(tts_config_extra)
                    
                    # Read settings
                    mode_val = st.session_state.get("timeline_mode", "original_sync")
                    style_val = st.session_state.get("trans_style", "faithful")
                    speed_limit_default_val = st.session_state.get("speed_limit_default", 1.5)
                    speed_limit_max_val = st.session_state.get("speed_limit_max", 2.0)
                    sub_pos_val = st.session_state.get("sub_pos", "None (không hiện)")
                    subtitle_align_val = {
                        "None (không hiện)": 0,
                        "Bottom Center (dưới giữa)": 2,
                        "Top Center (trên giữa)": 6,
                        "Middle Center (giữa màn hình)": 10,
                    }.get(sub_pos_val, 0)
                    
                    config = JobConfig(
                        video_path=vid_path,
                        output_dir=output_dir,
                        timeline_mode=TimelineMode(mode_val),
                        translation_style=TranslationStyle(style_val),
                        asr_plugin="faster_whisper",
                        translator_plugin="llama_cpp",
                        tts_plugin=chosen_tts_plugin,
                        separator_plugin="demucs",
                        source_language=None,       # auto-detect
                        target_language="vi",       # always Vietnamese
                        speed_limit_default=speed_limit_default_val,
                        speed_limit_max=speed_limit_max_val,
                        model_paths={
                            "asr":        chosen_whisper_path,
                            "translator": chosen_translator_path,
                            "tts":        chosen_tts_path,
                        },
                        subtitle_align=subtitle_align_val,
                    )
                    
                    # Persistent Cache inside output_folder/.cache
                    cache_manager = CacheManager(os.path.join(output_folder, ".cache"))
                    model_manager = ModelManager()
                    runner = PipelineRunner(
                        config=config,
                        cache_manager=cache_manager,
                        model_manager=model_manager,
                    )
                    runner._llama_config = llama_config
                    runner._tts_config = final_tts_config
                    
                    stage_labels = {
                        "audio_extraction":  "🔊 Trích xuất âm thanh",
                        "voice_separation":  "🎵 Tách giọng & nhạc nền (Demucs)",
                        "asr":               "🎙️ Nhận diện giọng nói tự động (Whisper)",
                        "translation":       "🧠 Dịch thuật sang tiếng Việt (LLM)",
                        "tts":               "🔈 Tổng hợp giọng đọc tiếng Việt (TTS)",
                        "timeline_build":    "⏱️ Căn chỉnh mốc thời gian",
                        "audio_mixing":      "🎚️ Trộn âm thanh",
                        "render":            "🎬 Xuất video cuối cùng",
                        "completed":         "✅ Hoàn thành!",
                    }
                    
                    def on_progress(stage: str, progress: float) -> None:
                        label = stage_labels.get(stage, stage)
                        detail_progress_bar.progress(min(progress / 100.0, 1.0))
                        detail_status_text.markdown(f"**Chi tiết:** {label} — {progress:.0f}%")
                    
                    t_start = time.perf_counter()
                    try:
                        output_video_path = runner.run(progress_callback=on_progress)
                        
                        # Copy outputs to output_folder
                        shutil.copy2(output_video_path, dest_video_path)
                        
                        srt_source = os.path.join(output_dir, "subtitles.srt")
                        if os.path.exists(srt_source):
                            dest_srt_path = os.path.join(output_folder, f"translated_{base_no_ext}.srt")
                            shutil.copy2(srt_source, dest_srt_path)
                            
                        elapsed = time.perf_counter() - t_start
                        log_messages.append(f"✅ **Thành công** dịch `{vid_name}` ({elapsed:.1f} giây)")
                        success_count += 1
                    except Exception as e:
                        log_messages.append(f"❌ **Lỗi** dịch `{vid_name}`: {str(e)}")
                        failed_videos.append((vid_name, str(e)))
                    finally:
                        log_area.markdown("\n".join(log_messages))
                        shutil.rmtree(temp_dir, ignore_errors=True)
                
                batch_progress_bar.progress(1.0)
                batch_status_text.markdown(f"🎉 Hoàn thành dịch hàng loạt! Thành công: **{success_count}/{total_videos}** video.")
                
                st.session_state["_batch_results"] = {
                    "success_count": success_count,
                    "total_count": total_videos,
                    "failed_videos": failed_videos
                }
                
                # Clear single-video state to hide single-video subtitle editor
                st.session_state.pop("_result_video_path", None)

            finally:
                # Do NOT remove temp_dir — subtitle editor still needs the files!
                pass

# ──────────────────────────────────────────────────────────────
# Subtitle Editor — shown after processing
# ──────────────────────────────────────────────────────────────

if "_result_video_path" in st.session_state and st.session_state.get("_result_mode") == "single":
    result_video = st.session_state["_result_video_path"]
    result_dir   = st.session_state["_result_output_dir"]
    result_segs  = st.session_state["_result_segments"]
    result_name  = st.session_state.get("_result_video_name", "dubbed")

    st.markdown("---")
    st.markdown("## 📝 Chỉnh Phụ Đề")
    st.caption("Tùy chỉnh style, vị trí và cỡ chữ phụ đề — sau đó nhấn **Áp dụng & Xuất** để tạo video mới.")

    with st.container():
        sub_col1, sub_col2, sub_col3 = st.columns([1, 1, 1])

        with sub_col1:
            st.markdown("**🎨 Nền phụ đề**")
            bg_choice = st.radio(
                "Chọn nền",
                options=["Nền trắng, chữ đen", "Nền vàng, chữ đen"],
                index=st.session_state.get("_sub_bg_idx", 0),
                key="sub_bg_radio",
                label_visibility="collapsed",
            )
            bg_key = "white" if bg_choice.startswith("Nền trắng") else "yellow"

            # Preview swatch
            swatch_bg = "#FFFFFF" if bg_key == "white" else "#FFFF00"
            st.markdown(
                f'<div style="background:{swatch_bg};color:#000;padding:8px 18px;'
                f'border-radius:6px;display:inline-block;font-weight:bold;'
                f'font-size:15px;border:1px solid #ccc;">Phụ đề mẫu ✓</div>',
                unsafe_allow_html=True
            )

        with sub_col2:
            st.markdown("**📏 Cỡ chữ**")
            font_size = st.slider(
                "Cỡ chữ (px)",
                min_value=20, max_value=72,
                value=st.session_state.get("_sub_font_size", 38),
                step=2,
                key="sub_font_slider",
                label_visibility="collapsed",
            )
            st.caption(f"Cỡ chữ hiện tại: **{font_size}px**")

        with sub_col3:
            st.markdown("**↕️ Vị trí dọc**")
            st.caption("0% = dưới cùng · 100% = trên cùng")
            vert_pct = st.slider(
                "Vị trí dọc (%)",
                min_value=0, max_value=95,
                value=st.session_state.get("_sub_vert_pct", 8),
                step=1,
                key="sub_vert_slider",
                label_visibility="collapsed",
                format="%d%%",
            )
            # Visual bar showing position
            bar_h     = 120
            dot_top   = int((1 - vert_pct / 95) * (bar_h - 16))
            bar_color = "#FFFF00" if bg_key == "yellow" else "#FFFFFF"
            st.markdown(
                f'<div style="position:relative;width:100%;height:{bar_h}px;'
                f'background:#222;border-radius:8px;border:1px solid #555;overflow:hidden;">'
                f'<div style="position:absolute;top:{dot_top}px;left:50%;transform:translateX(-50%);'
                f'background:{bar_color};color:#000;padding:2px 10px;border-radius:4px;'
                f'font-size:12px;font-weight:bold;white-space:nowrap;">SUB</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown("")

    apply_btn = st.button(
        "✅ Áp dụng & Xuất video có phụ đề",
        type="primary",
        use_container_width=True,
        key="apply_subtitle_btn",
    )

    if apply_btn:
        # Persist settings
        st.session_state["_sub_bg_idx"]    = 0 if bg_key == "white" else 1
        st.session_state["_sub_font_size"] = font_size
        st.session_state["_sub_vert_pct"]  = vert_pct

        style = SubtitleStyle(
            background=bg_key,
            font_size=font_size,
            vertical_pct=vert_pct,
        )

        ass_path     = os.path.join(result_dir, "subtitles_styled.ass")
        out_sub_path = os.path.join(result_dir, f"final_subtitled_{bg_key}_{font_size}px_{vert_pct}pct.mp4")

        try:
            with st.spinner("⏳ Đang tạo phụ đề và xuất video..."):
                save_ass(result_segs, style, ass_path)
                burn_subtitles(result_video, ass_path, out_sub_path)

            st.session_state["_subtitled_video_path"] = out_sub_path
            st.success("🎉 Video có phụ đề đã được xuất xong!")
            st.rerun()

        except Exception as e:
            st.error(f"❌ Lỗi khi xuất phụ đề: {e}")
            with st.expander("Chi tiết lỗi"):
                st.exception(e)

    # Show subtitled result if available
    if "_subtitled_video_path" in st.session_state:
        sub_vid = st.session_state["_subtitled_video_path"]
        if os.path.exists(sub_vid):
            st.markdown("### 🎬 Video Có Phụ Đề")
            with open(sub_vid, "rb") as f:
                sub_bytes = f.read()
            st.video(sub_bytes)
            bg_label = "trắng" if st.session_state.get("_sub_bg_idx", 0) == 0 else "vàng"
            fs_label = st.session_state.get("_sub_font_size", 38)
            vp_label = st.session_state.get("_sub_vert_pct", 8)
            st.download_button(
                label="📥 Tải video có phụ đề (.mp4)",
                data=sub_bytes,
                file_name=f"{result_name}_subtitled_{bg_label}_{fs_label}px.mp4",
                mime="video/mp4",
                use_container_width=True,
                key="dl_subtitled_btn",
            )
            st.caption(
                f"Cài đặt hiện tại: nền **{bg_label}**, cỡ chữ **{fs_label}px**, "
                f"vị trí **{vp_label}%** từ dưới"
            )

# ── Batch Results Summary ─────────────────────────────────────────
if "_batch_results" in st.session_state and st.session_state.get("_result_mode") == "batch":
    results = st.session_state["_batch_results"]
    st.markdown("---")
    st.markdown("## 📊 Kết quả dịch hàng loạt")
    st.success(f"🎉 Đã hoàn thành dịch hàng loạt! Thành công: **{results['success_count']}/{results['total_count']}** video.")
    if results["failed_videos"]:
        st.error("⚠️ Một số video gặp lỗi:")
        for vid, err in results["failed_videos"]:
            st.markdown(f"- `{vid}`: *{err}*")

