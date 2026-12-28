import streamlit as st
import pandas as pd
import textwrap
import tensorflow as tf
from pathlib import Path
from PIL import Image

from src.gradcam import generate_gradcam
from src.predict import predict_image
from src.predict_general import predict_general


# =========================================================
# 1. KONFIGURASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Rice Pest AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. DATASET DAN HASIL EVALUASI
# =========================================================

CLASS_NAMES = [
    "Cecidomyiidae",
    "Chloropidae",
    "Cicadellidae",
    "Crambidae",
    "Curculionidae",
    "Delphacidae",
    "Ephydridae",
    "Hesperiidae",
    "Noctuidae",
    "Phlaeothripidae",
    "Thripidae"
]

TRAIN_COUNTS = [
    349, 131, 741, 420, 855, 1454,
    191, 331, 217, 722, 392
]

VAL_COUNTS = [
    52, 16, 64, 53, 107, 190,
    15, 43, 18, 60, 35
]

TEST_COUNTS = [
    34, 17, 133, 56, 134, 146,
    21, 39, 21, 76, 35
]

TOTAL_COUNTS = [
    435, 164, 938, 529, 1096, 1790,
    227, 413, 256, 858, 462
]

CNN_ACCURACY = 16.29
MOBILENET_ACCURACY = 73.88


# =========================================================
# 3. CSS DAN ANIMASI
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap'
);

:root {
    --bg: #090d0a;
    --surface: #111912;
    --surface2: #172219;
    --border: #2a392d;
    --accent: #bde995;
    --accent2: #8fb96e;
    --text: #edf3ed;
    --muted: #94a195;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 85% 5%,
            rgba(126, 173, 93, 0.13),
            transparent 28%
        ),
        radial-gradient(
            circle at 5% 85%,
            rgba(73, 117, 74, 0.10),
            transparent 30%
        ),
        linear-gradient(135deg, #090d0a, #101811, #090d0a);

    background-size: 200% 200%;
    animation: backgroundMove 18s ease infinite;
    color: var(--text);
}

@keyframes backgroundMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0d140e;
    border-right: 1px solid var(--border);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    animation: pageEnter .65s ease;
}

@keyframes pageEnter {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* BRAND */

.brand-logo {
    width: 48px;
    height: 48px;
    border-radius: 15px;
    background: var(--accent);
    color: #101810;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 27px;
    margin-bottom: 13px;
}

.brand-name {
    color: var(--accent);
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -.5px;
}

.brand-caption {
    color: #879487;
    font-size: 10px;
    letter-spacing: 1.8px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px;
    border: 1px solid #3a503b;
    border-radius: 22px;
    background:
        radial-gradient(
            circle at 90% 25%,
            rgba(189, 233, 149, .17),
            transparent 28%
        ),
        linear-gradient(130deg, #1a291c, #101811);
    margin-bottom: 28px;
    animation: heroEnter .8s ease;
}

@keyframes heroEnter {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.hero-tag {
    display: inline-block;
    padding: 7px 13px;
    border: 1px solid #516b4b;
    border-radius: 30px;
    background: rgba(189, 233, 149, .10);
    color: var(--accent);
    font-size: 10px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.hero-title {
    color: #f2f6f0;
    font-size: 36px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1.3px;
    margin-top: 18px;
}

.hero-description {
    color: #a7b4a8;
    font-size: 14px;
    line-height: 1.8;
    max-width: 650px;
    margin-top: 13px;
}

/* HEADINGS */

.page-title {
    color: #f1f5ef;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1px;
}

.page-description {
    color: var(--muted);
    font-size: 13px;
    margin-top: 5px;
    margin-bottom: 25px;
}

.section-heading {
    color: #e8f0e8;
    font-size: 19px;
    font-weight: 700;
    margin-top: 28px;
    margin-bottom: 5px;
}

.section-caption {
    color: #89988c;
    font-size: 12px;
    margin-bottom: 16px;
}

/* METRIC CARDS */

.metric-card {
    position: relative;
    overflow: hidden;
    min-height: 137px;
    padding: 21px;
    border-radius: 17px;
    border: 1px solid #2d3c30;
    background: linear-gradient(145deg, #172219, #111811);
    transition: all .3s ease;
}

.metric-card:hover {
    transform: translateY(-6px);
    border-color: #9acb75;
    box-shadow: 0 12px 30px rgba(156, 206, 113, .13);
}

.metric-card::after {
    content: "";
    position: absolute;
    width: 100px;
    height: 100px;
    right: -35px;
    bottom: -45px;
    border-radius: 50%;
    background: rgba(189, 233, 149, .07);
}

.metric-label {
    color: #9eac9f;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: var(--accent);
    font-size: 30px;
    font-weight: 800;
    margin-top: 13px;
}

.metric-note {
    color: #89968a;
    font-size: 11px;
    margin-top: 5px;
}

/* PANELS */

.panel {
    background: #121a13;
    border: 1px solid #2c3a2f;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
    transition: border-color .3s ease;
}

.panel:hover {
    border-color: #58724d;
}

/* PREDICTION */

.prediction-panel {
    background: linear-gradient(145deg, #1a291c, #111912);
    border: 1px solid #496344;
    border-radius: 18px;
    padding: 25px;
    animation: resultEnter .55s ease;
}

@keyframes resultEnter {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.prediction-label {
    color: #99a998;
    font-size: 10px;
    letter-spacing: 2px;
}

.prediction-class {
    color: var(--accent);
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

.prediction-confidence {
    color: #c1cec1;
    font-size: 13px;
    margin-top: 8px;
}

/* PROGRESS */

.progress-track {
    width: 100%;
    height: 9px;
    background: #2a372c;
    border-radius: 20px;
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #83ad60, #c6f09e);
    border-radius: 20px;
    transform-origin: left;
    animation: progressEnter 1s ease;
}

@keyframes progressEnter {
    from { transform: scaleX(0); }
    to { transform: scaleX(1); }
}

/* SCANNER */

.scanner {
    position: relative;
    height: 105px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border: 1px solid #526b4a;
    border-radius: 14px;
    background: #111a12;
    color: var(--accent);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.scanner::after {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 100%;
    height: 2px;
    background: var(--accent);
    box-shadow: 0 0 15px var(--accent);
    animation: scanMove 1.8s ease-in-out infinite;
}

@keyframes scanMove {
    0% { top: 0; }
    50% { top: 100%; }
    100% { top: 0; }
}

/* BUTTON */

.stButton > button {
    background: var(--accent);
    color: #101810;
    border: 1px solid var(--accent);
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
    transition: all .25s ease;
}

.stButton > button:hover {
    background: #d4f5b5;
    color: #101810;
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(189, 233, 149, .17);
}

/* UPLOADER */

[data-testid="stFileUploader"] {
    background: #121b13;
    border: 1px dashed #50694b;
    border-radius: 14px;
    padding: 14px;
}

/* IMAGE */

[data-testid="stImage"] img {
    border-radius: 13px;
    transition: transform .3s ease;
}

[data-testid="stImage"] img:hover {
    transform: scale(1.015);
}

/* TABLE */

[data-testid="stDataFrame"] {
    border: 1px solid #2b3a2e;
    border-radius: 12px;
    overflow: hidden;
}

/* FOOTER */

.footer {
    border-top: 1px solid #29372c;
    padding-top: 22px;
    margin-top: 45px;
    text-align: center;
    color: #7f8d80;
    font-size: 11px;
    letter-spacing: .5px;
}

/* ACCESSIBILITY */

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. KOMPONEN TAMPILAN
# =========================================================

def page_header(title, description):
    st.markdown(f"## {title}")
    st.caption(description)


def section(title, caption=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if caption:
        st.markdown(
            f'<div class="section-caption">{caption}</div>',
            unsafe_allow_html=True
        )


def metric(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_output(filename, caption):
    path = OUTPUT_DIR / filename

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.warning(
            f"File visualisasi belum ditemukan: {filename}"
        )



def confidence_bar(name, value, index):
    value = max(0, min(float(value), 100))

    html = (
        f'<div style="margin-bottom:17px;">'
        f'<div style="display:flex;justify-content:space-between;'
        f'color:#dce8dc;font-size:12px;margin-bottom:7px;">'
        f'<span>{index}. {name}</span>'
        f'<b style="color:#c6ef9c;">{value:.2f}%</b>'
        f'</div>'
        f'<div class="progress-track">'
        f'<div class="progress-fill" style="width:{value}%;"></div>'
        f'</div>'
        f'</div>'
    )

    st.markdown(html, unsafe_allow_html=True)


def info_panel(title, paragraphs):
    st.markdown(
        f"""
        <div class="panel">
            <h3 style="
                color:#bde995;
                font-size:18px;
                margin-top:0;
                margin-bottom:15px;
            ">
                {title}
            </h3>
        """,
        unsafe_allow_html=True
    )

    for paragraph in paragraphs:
        st.markdown(
            f"""
            <div style="
                color:#dce8dc;
                font-size:13px;
                line-height:1.8;
                margin-bottom:10px;
            ">
                {paragraph}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# 5. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-logo">🌾</div>
    <div class="brand-name">RICE PEST AI</div>
    <div class="brand-caption">INTELLIGENCE SYSTEM</div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("**NAVIGATION**")

    page = st.radio(
    "Menu",
    [
        "Dashboard",
        "Prediksi Hama",
        "Prediksi Gambar Umum",
        "Evaluasi Model",
        "Visualisasi",
        "Dataset Explorer"
    ],
    label_visibility="collapsed"
)

    st.markdown("---")

    st.markdown("**ACTIVE MODEL**")

    st.markdown("""
    <div class="panel">
        <div style="color:#bde995;font-weight:700;">
            MobileNetV2
        </div>
        <div style="color:#89968a;font-size:11px;">
            Transfer Learning
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("UAP Machine Learning Project")
    st.caption("Rice Pest Classification")


# =========================================================
# 6. DASHBOARD
# =========================================================

if page == "Dashboard":

    
    # HERO DASHBOARD

    st.markdown(
        """
        <div class="hero">
            <div class="hero-tag">
                DEEP LEARNING APPLICATION
            </div>
            <div class="hero-title">
                Intelligent Rice Pest
                Classification System
            </div>
            <div class="hero-description">
                Sistem identifikasi hama padi menggunakan teknologi
                Deep Learning dengan membandingkan CNN dan MobileNetV2.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    section(
        "Project Overview",
        "Ringkasan dataset dan performa model"
    )

    cols = st.columns(4)

    with cols[0]:
        metric("TOTAL IMAGES", "4,559", "Original images")

    with cols[1]:
        metric("TOTAL OBJECTS", "7,168", "Processed objects")

    with cols[2]:
        metric("PEST CLASSES", "11", "Classification classes")

    with cols[3]:
        metric("BEST ACCURACY", "73.88%", "MobileNetV2")

    section(
        "Model Performance",
        "Perbandingan hasil pengujian model"
    )

    col1, col2 = st.columns([1.15, 1])

    with col1:
        show_output(
            "comparison_test_accuracy.png",
            "Perbandingan test accuracy"
        )

    with col2:

        metric(
            "CNN ACCURACY",
            "16.29%",
            "Baseline model"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric(
            "MOBILENETV2 ACCURACY",
            "73.88%",
            "Transfer learning model"
        )

    section("Dataset Distribution")

    show_output(
        "distribusi_dataset.png",
        "Distribusi objek berdasarkan kelas"
    )

    section("About This Project")

    info_panel(
        "Rice Pest Classification",
        [
            "Penelitian ini menggunakan dataset RP11 yang terdiri dari **11 kelas hama padi**.",
            "Data diproses melalui tahapan anotasi, cropping objek, resize gambar, serta pembagian dataset menjadi training, validation, dan testing.",
            "Dua model Deep Learning digunakan dalam eksperimen, yaitu **Convolutional Neural Network (CNN)** dan **MobileNetV2**."
        ]
    )

# =========================================================
# 7. PREDIKSI HAMA
# =========================================================


elif page == "Prediksi Hama":

    page_header(
        "Prediksi Hama Padi",
        "Identifikasi gambar hama menggunakan MobileNetV2 dengan Explainable AI"
    )

    uploaded_file = st.file_uploader(
        "Unggah gambar hama padi",
        type=["jpg", "jpeg", "png"],
        key="pest_image_uploader"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        filename = uploaded_file.name

        if st.session_state.get("active_filename") != filename:
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("gradcam_result", None)
            st.session_state["active_filename"] = filename

        col1, col2 = st.columns([1, 1], gap="large")

        # INPUT IMAGE
        with col1:

            section("Input Image")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(f"Nama file: {filename}")

        # AI IMAGE ANALYSIS
        with col2:

            section("AI Image Analysis")

            info_panel(
                "Classification Process",
                [
                    "Gambar dianalisis menggunakan model MobileNetV2.",
                    "Model menghasilkan probabilitas untuk masing-masing dari 11 kelas hama.",
                    "Grad-CAM digunakan untuk memperlihatkan area gambar yang memengaruhi prediksi."
                ]
            )

            if st.button(
                "✦ Mulai Prediksi",
                use_container_width=True,
                key="pest_predict_button"
            ):

                scanner = st.empty()

                try:

                    scanner.markdown(
                        '<div class="scanner">AI IMAGE SCANNING...</div>',
                        unsafe_allow_html=True
                    )

                    with st.spinner(
                        "MobileNetV2 sedang menganalisis gambar..."
                    ):

                        # Prediksi utama
                        result = predict_image(image)

                        # Generate Grad-CAM
                        gradcam_result = generate_gradcam(
                            image,
                            tf.keras.models.load_model(
                                "models/mobilenetv2_rice_pest.keras"
                            )
                        )

                    st.session_state["prediction_result"] = result
                    st.session_state["gradcam_result"] = gradcam_result

                    st.success(
                        "Prediksi dan analisis Grad-CAM berhasil!"
                    )

                except Exception as error:

                    st.error(f"Analisis gagal: {error}")

                    st.session_state.pop(
                        "prediction_result",
                        None
                    )

                    st.session_state.pop(
                        "gradcam_result",
                        None
                    )

                finally:

                    scanner.empty()

        # HASIL PREDIKSI
        result = st.session_state.get("prediction_result")

        if result is not None:

            st.markdown("---")

            section("Prediction Result")

            col1, col2 = st.columns(2, gap="large")

            # DETECTED CLASS
            with col1:

                prediction_html = (
                    '<div class="prediction-panel">'
                    '<div class="prediction-label">'
                    'DETECTED CLASS'
                    '</div>'
                    f'<div class="prediction-class">'
                    f'{result["predicted_class"]}'
                    '</div>'
                    '<div class="prediction-confidence">'
                    'Confidence: '
                    f'<b>{float(result["confidence"]):.2f}%</b>'
                    '</div>'
                    '</div>'
                )

                st.markdown(
                    prediction_html,
                    unsafe_allow_html=True
                )

            # TOP 3 PREDICTIONS
            with col2:

                section("Top 3 Predictions")

                for index, item in enumerate(
                    result["top_predictions"][:3],
                    start=1
                ):

                    confidence_bar(
                        item["class"],
                        item["confidence"],
                        index
                    )

            st.info(
                "Confidence merupakan probabilitas keluaran model, "
                "bukan jaminan bahwa hasil prediksi selalu benar."
            )

            # GRAD-CAM VISUALIZATION
            gradcam_result = st.session_state.get(
                "gradcam_result"
            )

            if gradcam_result is not None:

                st.markdown("---")

                section(
                    "Explainable AI - Grad-CAM",
                    "Visualisasi area gambar yang berkontribusi terhadap prediksi model"
                )

                grad_col1, grad_col2, grad_col3 = st.columns(
                    3,
                    gap="medium"
                )

                with grad_col1:

                    st.markdown("**Original Image**")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with grad_col2:

                    st.markdown("**Grad-CAM Heatmap**")

                    st.image(
                        gradcam_result["heatmap"],
                        use_container_width=True
                    )

                with grad_col3:

                    st.markdown("**Grad-CAM Overlay**")

                    st.image(
                        gradcam_result["overlay"],
                        use_container_width=True
                    )

                st.success(
                    "Grad-CAM berhasil memperlihatkan area gambar "
                    "yang berkontribusi terhadap prediksi model."
                )

                st.caption(
                    "Warna pada heatmap menunjukkan besarnya respons "
                    "aktivasi model. Area berwarna lebih terang "
                    "menunjukkan respons yang lebih kuat."
                )

    else:

        st.session_state.pop("prediction_result", None)
        st.session_state.pop("gradcam_result", None)
        st.session_state.pop("active_filename", None)

        info_panel(
            "Image Classification",
            [
                "Unggah gambar hama padi dengan format JPG, JPEG, atau PNG.",
                "Tekan tombol Mulai Prediksi untuk menjalankan klasifikasi dan Grad-CAM.",
                "Hasil akan menampilkan prediksi, confidence, dan visualisasi Explainable AI."
            ]
        )

# =========================================================
# 8. PREDIKSI GAMBAR UMUM
# =========================================================

elif page == "Prediksi Gambar Umum":

    page_header(
        "Prediksi Gambar Umum",
        "Identifikasi berbagai objek menggunakan MobileNetV2 ImageNet"
    )

    info_panel(
        "General Image Classification",
        [
            "Fitur ini menggunakan MobileNetV2 pretrained ImageNet untuk mengenali berbagai objek sehari-hari.",
            "Model dapat mengenali kategori seperti hewan, kendaraan, buah, bunga, makanan, dan berbagai objek lainnya.",
            "Sistem menampilkan lima kemungkinan prediksi dengan nilai confidence masing-masing."
        ]
    )

    uploaded_general = st.file_uploader(
        "Unggah gambar umum",
        type=["jpg", "jpeg", "png"],
        key="general_image_uploader"
    )

    if uploaded_general is not None:

        general_image = Image.open(uploaded_general).convert("RGB")
        general_filename = uploaded_general.name

        # Reset hasil jika gambar berubah
        if st.session_state.get("general_active_filename") != general_filename:
            st.session_state.pop("general_prediction_result", None)
            st.session_state["general_active_filename"] = general_filename

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:

            section("Uploaded Image")

            st.image(
                general_image,
                use_container_width=True
            )

            st.caption(f"Nama file: {general_filename}")

        with col2:

            section("AI Image Analysis")

            info_panel(
                "Image Recognition Process",
                [
                    "Gambar akan diubah ukurannya menjadi 224 × 224 piksel.",
                    "MobileNetV2 akan menganalisis gambar dan membandingkannya dengan kategori objek pada ImageNet."
                ]
            )

            if st.button(
                "✦ Analisis Gambar Umum",
                use_container_width=True,
                key="general_predict_button"
            ):

                scanner = st.empty()

                try:

                    scanner.markdown(
                        '<div class="scanner">GENERAL IMAGE SCANNING...</div>',
                        unsafe_allow_html=True
                    )

                    with st.spinner(
                        "MobileNetV2 sedang mengenali objek..."
                    ):
                        general_result = predict_general(general_image)

                    st.session_state["general_prediction_result"] = general_result

                    st.success("Analisis gambar berhasil!")

                except Exception as error:

                    st.error(f"Analisis gagal: {error}")

                    st.session_state.pop(
                        "general_prediction_result",
                        None
                    )

                finally:

                    scanner.empty()

        # HASIL PREDIKSI
        general_result = st.session_state.get(
            "general_prediction_result"
        )

        if general_result:

            st.markdown("---")

            section(
                "Prediction Result",
                "Lima kategori objek dengan probabilitas tertinggi"
            )

            best_prediction = general_result[0]

            col1, col2 = st.columns([1, 1], gap="large")

            with col1:

                general_html = (
                    '<div class="prediction-panel">'
                    '<div class="prediction-label">DETECTED OBJECT</div>'
                    f'<div class="prediction-class">'
                    f'{best_prediction["class"]}'
                    '</div>'
                    '<div class="prediction-confidence">'
                    f'Confidence: '
                    f'<b>{best_prediction["confidence"]:.2f}%</b>'
                    '</div>'
                    '</div>'
                )

                st.markdown(
                    general_html,
                    unsafe_allow_html=True
                )

            with col2:

                section("Top 5 Predictions")

                for index, item in enumerate(
                    general_result[:5],
                    start=1
                ):

                    confidence_bar(
                        item["class"],
                        item["confidence"],
                        index
                    )

            st.info(
                "Hasil merupakan prediksi model ImageNet. "
                "Confidence menunjukkan tingkat keyakinan model, "
                "bukan jaminan bahwa objek teridentifikasi dengan benar."
            )

    else:

        st.session_state.pop(
            "general_prediction_result",
            None
        )

        st.session_state.pop(
            "general_active_filename",
            None
        )

        info_panel(
            "Upload Your Image",
            [
                "Pilih gambar objek yang ingin dikenali.",
                "Format yang didukung adalah JPG, JPEG, dan PNG.",
                "Tekan tombol Analisis Gambar Umum untuk melihat hasil klasifikasi."
            ]
        )

# =========================================================
# 8. EVALUASI MODEL
# =========================================================

elif page == "Evaluasi Model":

    page_header(
        "Evaluasi Model",
        "Analisis performa CNN dan MobileNetV2"
    )

    section("Performance Summary")

    col1, col2 = st.columns(2)

    with col1:
        metric("CNN ACCURACY", "16.29%", "Test dataset")

    with col2:
        metric("MOBILENETV2 ACCURACY", "73.88%", "Test dataset")

    section("Comparison Metrics")

    comparison = pd.DataFrame({
        "Model": ["CNN", "MobileNetV2"],
        "Accuracy": [0.1629, 0.7388],
        "Macro Precision": [0.08, 0.74],
        "Macro Recall": [0.17, 0.80],
        "Macro F1-score": [0.10, 0.76],
        "Weighted F1-score": [0.10, 0.74]
    })

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "Macro Precision": "{:.2f}",
            "Macro Recall": "{:.2f}",
            "Macro F1-score": "{:.2f}",
            "Weighted F1-score": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    section("Accuracy Comparison")

    accuracy_df = pd.DataFrame({
        "Test Accuracy (%)": [16.29, 73.88]
    }, index=["CNN", "MobileNetV2"])

    st.bar_chart(accuracy_df)

    section("MobileNetV2 Classification Report")

    report = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Precision": [
            0.83, 0.74, 0.81, 0.92, 0.87,
            0.71, 0.53, 0.97, 0.74, 0.51, 0.48
        ],
        "Recall": [
            0.88, 0.82, 0.61, 0.84, 0.77,
            0.71, 0.81, 1.00, 0.95, 0.54, 0.89
        ],
        "F1-score": [
            0.86, 0.78, 0.70, 0.88, 0.82,
            0.71, 0.64, 0.99, 0.83, 0.53, 0.63
        ],
        "Support": [
            34, 17, 133, 56, 134, 146,
            21, 39, 21, 76, 35
        ]
    })

    st.dataframe(
        report.style.format({
            "Precision": "{:.2f}",
            "Recall": "{:.2f}",
            "F1-score": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    section("Confusion Matrix")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**CNN**")
        show_output(
            "cnn_confusion_matrix.png",
            "CNN Confusion Matrix"
        )

    with col2:
        st.markdown("**MobileNetV2**")
        show_output(
            "mobilenet_confusion_matrix.png",
            "MobileNetV2 Confusion Matrix"
        )

    section("Evaluation Interpretation")

    info_panel(
        "Model Comparison Result",
        [
            "MobileNetV2 memperoleh akurasi pengujian sebesar **73,88%**, sedangkan CNN memperoleh **16,29%**.",
            "MobileNetV2 memiliki macro F1-score sebesar **0,76**.",
            "Berdasarkan hasil eksperimen tersebut, MobileNetV2 menunjukkan performa lebih baik dibandingkan CNN pada dataset pengujian ini."
        ]
    )


# =========================================================
# 9. VISUALISASI
# =========================================================

elif page == "Visualisasi":

    page_header(
        "Training Visualization",
        "Visualisasi proses pelatihan dan hasil eksperimen"
    )

    section(
        "Accuracy History",
        "Perbandingan training dan validation accuracy"
    )

    show_output(
        "comparison_accuracy.png",
        "Accuracy comparison"
    )

    section(
        "Loss History",
        "Perbandingan training dan validation loss"
    )

    show_output(
        "comparison_loss.png",
        "Loss comparison"
    )

    section(
        "Test Accuracy",
        "Perbandingan akurasi pengujian"
    )

    show_output(
        "comparison_test_accuracy.png",
        "Test accuracy comparison"
    )

    section(
        "Confusion Matrix",
        "Perbandingan hasil klasifikasi kedua model"
    )

    show_output(
        "comparison_confusion_matrix.png",
        "Confusion matrix comparison"
    )


# =========================================================
# 10. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    page_header(
        "Dataset Explorer",
        "Eksplorasi dataset RP11 dan distribusi kelas hama padi"
    )

    section(
        "Dataset Overview",
        "Ringkasan data yang digunakan dalam penelitian"
    )

    cols = st.columns(4)

    with cols[0]:
        metric("IMAGES", "4,559", "Original images")

    with cols[1]:
        metric("OBJECTS", "7,168", "Processed objects")

    with cols[2]:
        metric("CLASSES", "11", "Pest categories")

    with cols[3]:
        metric("IMAGE SIZE", "224 × 224", "Preprocessed images")

    section(
        "Dataset Information",
        "Informasi sumber dan karakteristik dataset"
    )

    info_panel(
        "RP11 Rice Pest Dataset",
        [
            "Dataset RP11 digunakan untuk membangun sistem klasifikasi hama padi berbasis Deep Learning.",
            "Dataset ini memiliki **11 kelas hama** dengan anotasi objek menggunakan format YOLO.",
            "Pada tahap preprocessing, objek dipotong berdasarkan bounding box anotasi, dikelompokkan berdasarkan kelas, kemudian diubah ukurannya menjadi **224 × 224 piksel**."
        ]
    )

    section("Preprocessing Steps")

    with st.container(border=True):

        st.markdown("**Tahapan preprocessing dataset:**")

        st.markdown("""
        1. Membaca anotasi objek dalam format YOLO.
        2. Mengambil koordinat bounding box setiap objek.
        3. Melakukan cropping berdasarkan bounding box.
        4. Mengelompokkan gambar berdasarkan kelas hama.
        5. Mengubah ukuran gambar menjadi 224 × 224 piksel.
        """)

    section(
        "Dataset Split",
        "Pembagian data asli dan objek hasil preprocessing"
    )

    split_df = pd.DataFrame({
        "Subset": ["Training", "Validation", "Testing"],
        "Original Images": [3647, 455, 457],
        "Processed Objects": [5803, 653, 712]
    })

    st.dataframe(
        split_df,
        use_container_width=True,
        hide_index=True
    )

    section(
        "Class Distribution",
        "Jumlah objek pada setiap kelas hama"
    )

    class_df = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Training": TRAIN_COUNTS,
        "Validation": VAL_COUNTS,
        "Testing": TEST_COUNTS,
        "Total": TOTAL_COUNTS
    })

    st.dataframe(
        class_df,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        class_df.set_index("Class")[["Total"]],
        horizontal=True
    )

    section(
        "Distribution by Dataset Split",
        "Distribusi kelas pada training, validation, dan testing"
    )

    show_output(
        "distribusi_dataset.png",
        "Dataset distribution"
    )

    section("Class Imbalance Analysis")

    info_panel(
        "Distribusi Kelas Tidak Seimbang",
        [
            "Delphacidae merupakan kelas dengan jumlah objek terbanyak, yaitu **1.790 objek**.",
            "Chloropidae merupakan kelas dengan jumlah objek paling sedikit, yaitu **164 objek**.",
            "Ketidakseimbangan data dapat memengaruhi proses pembelajaran. Oleh karena itu, class weighting diterapkan pada proses training untuk membantu menangani perbedaan jumlah data antar kelas."
        ]
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Kelas terbanyak",
            "Delphacidae",
            "1.790 objek"
        )

    with col2:
        st.metric(
            "Kelas paling sedikit",
            "Chloropidae",
            "164 objek"
        )

    section("Dataset Source")

    st.markdown(
        "[RP11 Rice Pest Dataset - Kaggle]"
        "(https://www.kaggle.com/datasets/dingbiao11/"
        "rp11-a-dataset-focus-on-adult-rice-pest)"
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    RICE PEST AI CLASSIFICATION
    <br><br>
    Deep Learning · CNN · MobileNetV2
    <br>
    UAP MACHINE LEARNING PROJECT
</div>
""", unsafe_allow_html=True)