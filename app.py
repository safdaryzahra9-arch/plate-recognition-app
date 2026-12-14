import os
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

st.set_page_config(
    page_title="سامانه هوشمند تشخیص پلاک خودرو",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-white: #ffffff;
    --bg-offwhite: #fafafa;
    --bg-soft-orange: #fff7ed;
    --black-main: #0f0f0f;
    --black-soft: #1f1f1f;
    --border-light: #e5e5e5;
    --orange-primary: #ff6b00;
    --orange-hover: #e55f00;
    --orange-accent: #ff8c38;
}

html, body, [class*="css"] {
    font-family: 'Vazirmatn', sans-serif !important;
    direction: rtl;
    text-align: right;
}

.stApp {
    background-color: var(--bg-offwhite);
    color: var(--black-main);
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: var(--black-main) !important;
    color: var(--bg-white) !important;
    border-left: 3px solid var(--orange-primary);
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] span {
    color: var(--bg-white) !important;
}

/* Fix Selectbox in Dark Sidebar so text is clearly visible */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #1f1f1f !important;
    border: 1.5px solid #ff6b00 !important;
    border-radius: 10px !important;
    color: #ffffff !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: #ffffff !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
    fill: #ff6b00 !important;
}

/* Dropdown menu list styling */
div[data-baseweb="popover"] ul {
    background-color: #1f1f1f !important;
    border: 1px solid #ff6b00 !important;
}

div[data-baseweb="popover"] li {
    color: #ffffff !important;
    background-color: #1f1f1f !important;
}

div[data-baseweb="popover"] li:hover {
    background-color: #ff6b00 !important;
    color: #ffffff !important;
}

/* Hero Box */
.hero-box {
    background: linear-gradient(135deg, #0f0f0f 0%, #1c1c1c 70%, #2b1608 100%);
    color: #ffffff;
    border-right: 6px solid #ff6b00;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.12);
}

.hero-box h1 {
    margin: 0 0 8px 0;
    font-size: 1.75rem;
    font-weight: 800;
    color: #ffffff;
}

.hero-box h1 span {
    color: #ff6b00;
}

.hero-box p {
    margin: 0;
    color: #d4d4d4;
    font-size: 0.95rem;
    line-height: 1.8;
}

/* Plate Card - Perfectly Fitted Inside Container */
.plate-card {
    background-color: #ffffff;
    border: 2px solid #0f0f0f;
    border-top: 6px solid #ff6b00;
    border-radius: 16px;
    padding: 18px 16px;
    text-align: center;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.06);
    margin-bottom: 16px;
    width: 100%;
    box-sizing: border-box;
    overflow: hidden;
}

.plate-title {
    font-size: 0.88rem;
    color: #525252;
    margin-bottom: 10px;
    font-weight: 600;
}

.plate-value {
    direction: ltr;
    font-size: clamp(1.45rem, 2.2vw, 1.95rem);
    font-weight: 800;
    letter-spacing: 2px;
    color: #0f0f0f;
    background-color: #fff7ed;
    border: 1.5px solid #ff6b00;
    border-radius: 12px;
    padding: 12px 14px;
    display: block;
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    margin: 0 auto;
    word-break: break-word;
}

/* Metric Cards */
.metric-box {
    background-color: #ffffff;
    border: 1px solid #e5e5e5;
    border-right: 4px solid #ff6b00;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-sizing: border-box;
}

.metric-label {
    font-size: 0.8rem;
    color: #525252;
    margin-bottom: 4px;
}

.metric-val {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0f0f0f;
}

/* Buttons */
div.stButton > button[kind="primary"] {
    background-color: #ff6b00 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.6rem 1.2rem !important;
    transition: all 0.2s ease;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #e55f00 !important;
    box-shadow: 0 4px 12px rgba(255, 107, 0, 0.35);
}

div.stButton > button[kind="secondary"] {
    background-color: #0f0f0f !important;
    color: #ffffff !important;
    border: 1px solid #0f0f0f !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="secondary"]:hover {
    border-color: #ff6b00 !important;
    color: #ff8c38 !important;
}

.info-banner {
    background-color: #fff7ed;
    border: 1px solid #fed7aa;
    border-right: 4px solid #ff6b00;
    border-radius: 10px;
    padding: 12px 16px;
    color: #1f1f1f;
    font-size: 0.88rem;
    line-height: 1.75;
    margin-top: 10px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CRNN_MODEL_URL = "https://huggingface.co/Dibachain/Platrix/resolve/main/ocr_crnn.onnx"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "ocr_crnn.onnx")

CRNN_LABELS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "ا", "ب", "ت", "ث", "ج", "ح", "د", "ز", "س", "ش",
    "ص", "ط", "ع", "ق", "ل", "م", "ن", "ه", "و", "پ", "ژ", "ی"
]

PERSIAN_LETTERS = "آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
PERSIAN_DIGIT_MAP = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
LATIN_DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩كيبۀة", "01234567890123456789کیبهه")


@st.cache_resource(show_spinner="در حال بارگذاری مدل تخصصی تشخیص پلاک ایرانی (CRNN)...")
def load_crnn_session() -> ort.InferenceSession:
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(CRNN_MODEL_URL, MODEL_PATH)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])


def normalize_text(text: str) -> str:
    return (text or "").translate(LATIN_DIGIT_MAP)


def to_persian_digits(text: str) -> str:
    return (text or "").translate(PERSIAN_DIGIT_MAP)


def format_iranian_plate(raw: str) -> Optional[Dict[str, str]]:
    normalized = normalize_text(raw)
    chars = [ch for ch in normalized if ch.isdigit() or ch in PERSIAN_LETTERS]
    for i in range(len(chars) - 7):
        part = chars[i : i + 8]
        if (
            part[0].isdigit()
            and part[1].isdigit()
            and part[2] in PERSIAN_LETTERS
            and all(c.isdigit() for c in part[3:8])
        ):
            two_digits = to_persian_digits("".join(part[0:2]))
            letter = part[2]
            three_digits = to_persian_digits("".join(part[3:6]))
            iran_code = to_persian_digits("".join(part[6:8]))
            return {
                "raw": "".join(part),
                "formatted": f"{two_digits} {letter} {three_digits} | {iran_code}",
            }
    return None


def find_plate_bounds(image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    gray = np.array(image.convert("L"))
    h, w = gray.shape
    mask = gray < 238
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None

    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    box_w = max_x - min_x + 1
    box_h = max_y - min_y + 1
    aspect = box_w / max(1, box_h)
    width_fill = box_w / w
    height_fill = box_h / h

    if aspect < 3.1 or aspect > 5.6 or width_fill < 0.52 or height_fill < 0.28:
        return None

    pad_x = max(2, round(box_w * 0.012))
    pad_y = max(2, round(box_h * 0.045))
    x1 = max(0, min_x - pad_x)
    y1 = max(0, min_y - pad_y)
    x2 = min(w, max_x + 1 + pad_x)
    y2 = min(h, max_y + 1 + pad_y)
    return (x1, y1, x2, y2)


def prepare_crnn_tensor(plate_img: Image.Image, enhance: bool = False) -> np.ndarray:
    gray = plate_img.convert("L")
    if enhance:
        gray = ImageOps.autocontrast(gray, cutoff=2)
    resized = gray.resize((128, 32), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr[np.newaxis, np.newaxis, :, :]


def decode_crnn_output(logits: np.ndarray) -> Tuple[str, float]:
    classes = len(CRNN_LABELS) + 1
    if logits.shape[-1] == classes:
        time_steps = logits.shape[-2]
        class_major = False
    elif logits.shape[-2] == classes:
        time_steps = logits.shape[-1]
        class_major = True
    else:
        raise ValueError("ابعاد خروجی مدل CRNN با انتظار برنامه مطابقت ندارد.")

    blank_idx = len(CRNN_LABELS)
    decoded: List[str] = []
    confidences: List[float] = []
    prev_idx = -1

    for t in range(time_steps):
        step_logits = logits[0, :, t] if class_major else logits[0, t, :]
        max_logit = float(np.max(step_logits))
        best_idx = int(np.argmax(step_logits))

        exps = np.exp(step_logits - max_logit)
        prob = float(1.0 / np.sum(exps))

        if best_idx != blank_idx and best_idx != prev_idx and best_idx < len(CRNN_LABELS):
            decoded.append(CRNN_LABELS[best_idx])
            confidences.append(prob)
        prev_idx = best_idx

    raw_text = "".join(decoded)
    avg_conf = (sum(confidences) / len(confidences) * 100.0) if confidences else 0.0
    return raw_text, avg_conf


def run_plate_recognition(
    image: Image.Image,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, object]:
    w, h = image.size
    crop_source = ""

    if crop_box is not None:
        cropped = image.crop(crop_box)
        crop_source = "محدوده انتخاب‌شده دستی"
    else:
        auto_box = find_plate_bounds(image)
        if auto_box is not None:
            cropped = image.crop(auto_box)
            crop_source = "برش خودکار پلاک از پس‌زمینه"
        else:
            ratio = w / max(1, h)
            if 3.1 <= ratio <= 5.6:
                cropped = image
                crop_source = "کل تصویر (نمای نزدیک پلاک)"
            else:
                return {
                    "success": False,
                    "error": "پلاک به‌صورت خودکار شناسایی نشد. لطفاً از بخش تنظیمات برش در نوار کناری، محدوده پلاک را انتخاب کنید.",
                }

    session = load_crnn_session()
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    tensor = prepare_crnn_tensor(cropped, enhance=False)
    outputs = session.run([output_name], {input_name: tensor})[0]
    raw_text, confidence = decode_crnn_output(outputs)
    formatted = format_iranian_plate(raw_text)
    method_used = "مدل تخصصی CRNN"

    if formatted is None or confidence < 82.0:
        tensor_enh = prepare_crnn_tensor(cropped, enhance=True)
        outputs_enh = session.run([output_name], {input_name: tensor_enh})[0]
        raw_enh, conf_enh = decode_crnn_output(outputs_enh)
        fmt_enh = format_iranian_plate(raw_enh)
        if (fmt_enh is not None and formatted is None) or (conf_enh > confidence + 3.0):
            raw_text = raw_enh
            confidence = conf_enh
            formatted = fmt_enh
            method_used = "مدل تخصصی CRNN + بهبود کنتراست"

    return {
        "success": True,
        "raw": raw_text,
        "formatted": formatted["formatted"] if formatted else None,
        "confidence": round(confidence, 1),
        "method": method_used,
        "crop_source": crop_source,
        "cropped_image": cropped,
    }


def main():
    st.markdown(
        """
        <div class="hero-box">
            <h1>🚘 سامانه هوشمند <span>تشخیص و خواندن پلاک خودرو</span></h1>
            <p>
                نسخه پایتون (Streamlit + ONNX Runtime) مجهز به مدل تخصصی CRNN پلاک ایران،
                برش هوشمند محدوده پلاک و قالب گرافیکی سفید، مشکی و نارنجی
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### ⚙️ تنظیمات تشخیص")
        st.selectbox(
            "نوع پلاک",
            options=["پلاک ایرانی (مدل تخصصی CRNN)"],
            index=0,
        )

        st.markdown("---")
        st.markdown("### ✂️ انتخاب دستی محدوده پلاک")
        use_manual_crop = st.checkbox("فعال‌سازی کادر برش دستی", value=False)
        crop_params = None

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.84rem; line-height:1.8; color:#e5e5e5;">
            <strong style="color:#ff8c38;">راهنمای سریع:</strong><br>
            • اگر تصویر فقط نمای نزدیک پلاک است، برنامه آن را خودکار تشخیص می‌دهد.<br>
            • اگر تصویر کل خودرو را نشان می‌دهد، گزینه <b>کادر برش دستی</b> را فعال کنید تا پلاک دقیق جدا شود.
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        st.markdown("#### 📷 بارگذاری تصویر خودرو یا پلاک")
        uploaded_file = st.file_uploader(
            "تصویر را انتخاب کنید یا اینجا رها کنید (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            w, h = image.size

            display_img = image.copy()
            if use_manual_crop:
                with st.sidebar:
                    x_pct = st.slider("شروع افقی (%)", 0, 90, 20)
                    y_pct = st.slider("شروع عمودی (%)", 0, 90, 45)
                    w_pct = st.slider("عرض کادر (%)", 10, 100, 60)
                    h_pct = st.slider("ارتفاع کادر (%)", 5, 100, 25)

                x1 = int(w * x_pct / 100)
                y1 = int(h * y_pct / 100)
                x2 = min(w, x1 + int(w * w_pct / 100))
                y2 = min(h, y1 + int(h * h_pct / 100))
                crop_params = (x1, y1, x2, y2)

                draw = ImageDraw.Draw(display_img)
                line_w = max(3, w // 250)
                draw.rectangle([x1, y1, x2, y2], outline="#ff6b00", width=line_w)

            st.image(display_img, caption=f"پیش‌نمایش تصویر ({w}×{h} پیکسل)", use_container_width=True)

            btn_col1, btn_col2 = st.columns([2, 1])
            with btn_col1:
                run_clicked = st.button("🚀 شروع تشخیص پلاک", type="primary", use_container_width=True)
            with btn_col2:
                if st.button("🗑️ پاک کردن نتیجه", type="secondary", use_container_width=True):
                    st.session_state.pop("last_result", None)
                    st.rerun()

            if run_clicked:
                with st.spinner("در حال پردازش تصویر و خواندن کاراکترهای پلاک..."):
                    res = run_plate_recognition(image, crop_box=crop_params)
                    st.session_state["last_result"] = res
        else:
            st.session_state.pop("last_result", None)
            st.markdown(
                """
                <div class="info-banner">
                    هنوز تصویری انتخاب نشده است. یک عکس از پلاک یا خودرو بارگذاری کنید تا تحلیل آغاز شود.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown("#### 📋 نتیجه تشخیص و خروجی")
        result = st.session_state.get("last_result")

        if result is None:
            st.markdown(
                """
                <div class="plate-card">
                    <div class="plate-title">شماره پلاک شناسایی‌شده</div>
                    <div class="plate-value">— — —</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">وضعیت سامانه</div>
                    <div class="metric-val">آماده دریافت تصویر</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not result["success"]:
            st.error(result["error"])
        else:
            shown_plate = result["formatted"] or to_persian_digits(result["raw"]) or "پلاک خوانا پیدا نشد"
            st.markdown(
                f"""
                <div class="plate-card">
                    <div class="plate-title">شماره پلاک شناسایی‌شده</div>
                    <div class="plate-value">{shown_plate}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">درصد اطمینان مدل</div>
                        <div class="metric-val">{to_persian_digits(str(result['confidence']))}٪</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m2:
                status_label = "الگوی استاندارد پلاک ایران" if result["formatted"] else "نیاز به بازبینی دستی"
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">وضعیت تحلیل</div>
                        <div class="metric-val">{status_label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-label">روش پردازش و منبع برش</div>
                    <div class="metric-val">{result['method']} — {result['crop_source']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result.get("cropped_image") is not None:
                st.image(result["cropped_image"], caption="ناحیه پلاک استخراج‌شده برای مدل", use_container_width=True)

            st.markdown("##### ✏️ اصلاح دستی نتیجه (در صورت نیاز)")
            manual_val = st.text_input(
                "اصلاح دستی پلاک",
                value=shown_plate,
                label_visibility="collapsed",
                placeholder="مثلاً: ۱۱ ب ۲۳۴ | ۱۱",
            )
            if st.button("✅ اعمال اصلاح دستی", type="secondary", use_container_width=True):
                parsed = format_iranian_plate(manual_val)
                st.session_state["last_result"]["formatted"] = parsed["formatted"] if parsed else manual_val
                st.rerun()


if __name__ == "__main__":
    main()
