import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import base64
import html
import cv2

from PIL import Image
from pathlib import Path

# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "logo_ikon.png"
LOGO_DATA_URI = f"data:image/png;base64,{base64.b64encode(LOGO_PATH.read_bytes()).decode('ascii')}"
MODEL_PATH = BASE_DIR / "models" / "best_mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)

# Isi dengan akurasi test model CNN Anda, contoh: CNN_ACCURACY = 65.20
CNN_ACCURACY = 39.00
MOBILENET_ACCURACY = 73.60

# Isi dengan akurasi test model CNN Anda, contoh: CNN_ACCURACY = 65.20
CNN_ACCURACY = 39.00
MOBILENET_ACCURACY = 73.60

st.set_page_config(
    page_title="PC Component Identification",
    page_icon=str(LOGO_PATH),
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. CSS
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root { --red: #DC2626; --red-dark: #B91C1C; --ink: #171717; --muted: #6B6B6B;
            --line: #EAEAEA; --tint: #FEF2F2; color-scheme: light; }

    .stApp { background: #fff; color: var(--ink); }
    .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li { color: var(--ink); }
    .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button {
        font-family: 'Plus Jakarta Sans', sans-serif; }
    header[data-testid="stHeader"], [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"], #MainMenu, footer { display: none; }
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 100% !important; padding: 0 clamp(18px, 5vw, 96px) 32px !important; }

    /* navbar */
    .st-key-nav { border-bottom: 1px solid var(--line); padding: 16px 0; }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 18px;
             letter-spacing: -.02em; white-space: nowrap; }
    .brand img { width: 42px; height: 42px; object-fit: contain; flex: 0 0 auto; }
    .st-key-menu, .st-key-menu [data-testid="stRadio"] { width: 100%; }
    .st-key-menu [role="radiogroup"] { width: 100%; justify-content: center; gap: 28px; }
    [data-testid="stRadioOption"] { margin: 0; padding: 6px 0; cursor: pointer;
                                    border-bottom: 2px solid transparent; transition: .2s; }
    [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) { display: none; }
    .stApp [data-testid="stRadioOption"] p { font-size: 14px; font-weight: 600; color: var(--muted); }
    [data-testid="stRadioOption"][data-selected="true"] { border-color: var(--red); }
    .stApp [data-testid="stRadioOption"][data-selected="true"] p,
    .stApp [data-testid="stRadioOption"]:hover p { color: var(--ink); }

    /* tombol */
    .stButton > button { background: #fff; border: 1px solid var(--line); border-radius: 10px;
                         padding: 11px 22px; transition: .2s; }
    .stButton > button p { font-weight: 700; font-size: 14px; white-space: nowrap; }
    .stButton > button:hover { border-color: var(--red); transform: translateY(-1px); }
    .stButton > button[data-testid="stBaseButton-primary"] { background: var(--red); border-color: var(--red); }
    .stApp .stButton > button[data-testid="stBaseButton-primary"] p { color: #fff; }
    .stButton > button[data-testid="stBaseButton-primary"]:hover { background: var(--red-dark); }

    /* beranda */
    .stApp .hero h1 { font-size: clamp(34px, 4.6vw, 68px); font-weight: 800; letter-spacing: -.04em;
                      line-height: 1.1; padding: 0; margin: 0 0 20px; }
    .hero h1 em { font-style: normal; color: var(--red); }
    .stApp .lead { color: var(--muted); font-size: 16px; line-height: 1.7; max-width: 520px; }
    .st-key-hero { padding: clamp(36px, 6vw, 88px) 0; }
    .art { width: 100%; max-height: 500px; object-fit: contain; animation: fade .7s ease both; }

    .section { margin: 40px 0 22px; }
    .stApp .section h2 { font-size: clamp(22px, 2.2vw, 32px); font-weight: 800; letter-spacing: -.03em; padding: 0; margin: 0; }
    .section p { margin: 6px 0 0; }
    .stApp .section p { color: var(--muted); }

    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 18px; }
    .card { border: 1px solid var(--line); border-radius: 14px; padding: 26px; transition: .2s; }
    .card:hover { border-color: #f3b4b4; transform: translateY(-3px); }
    .card i { font-style: normal; display: inline-flex; width: 38px; height: 38px; align-items: center;
              justify-content: center; border-radius: 10px; background: var(--tint); color: var(--red);
              font-weight: 800; margin-bottom: 18px; }
    .card b { display: block; font-size: 16px; margin-bottom: 6px; }
    .card span { color: var(--muted); font-size: 14px; line-height: 1.6; }

    .title { padding: 44px 0 26px; }
    .stApp .title h1 { font-size: clamp(28px, 3vw, 44px); font-weight: 800; letter-spacing: -.035em; padding: 0; margin: 0 0 8px; }
    .stApp .title p { color: var(--muted); margin: 0; }

    /* upload */
    [data-testid="stFileUploaderDropzone"] {
        background: #fff; border: 2px dashed #F5B5B5; border-radius: 14px; min-height: 260px; padding: 28px;
        display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 16px; }
    [data-testid="stFileUploaderDropzone"]::before {
        content: "\\2191"; width: 52px; height: 52px; border-radius: 50%; background: var(--tint);
        color: var(--red); font-size: 26px; display: flex; align-items: center; justify-content: center; }
    [data-testid="stFileUploaderDropzone"]::after {
        content: "Seret gambar ke sini atau pilih dari perangkat \\A Format: JPG, JPEG, PNG";
        white-space: pre-wrap; text-align: center; color: var(--muted); font-size: 13px; line-height: 2; order: 2; }
    [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
    .stApp [data-testid="stFileUploaderDropzone"] button { background: #fff; border: 1px solid var(--red);
        border-radius: 10px; order: 3; }
    .stApp [data-testid="stFileUploaderDropzone"] button * { color: var(--red); }
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] p { font-size: 0; }
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] p::after {
        content: "Pilih Foto"; font-size: 14px; font-weight: 700; }
    .stApp [data-testid="stFileChip"] { background: var(--tint); }
    .stApp [data-testid="stFileChip"] * { color: var(--ink); }

    .empty { min-height: 380px; border: 1px solid var(--line); border-radius: 14px; background: #FAFAFA;
             display: flex; align-items: center; justify-content: center; color: var(--muted); font-size: 14px; }
    .st-key-preview img { width: 100%; height: 380px; object-fit: contain; border: 1px solid var(--line);
                          border-radius: 14px; animation: fade .4s ease both; }

    /* hasil */
    .label { font-size: 13px; font-weight: 700; margin: 30px 0 12px; }
    .result { border: 1px solid var(--line); border-radius: 14px; padding: 28px; animation: fade .5s ease both; }
    .result small { color: var(--muted); }
    .name { font-size: clamp(28px, 3vw, 46px); font-weight: 800; letter-spacing: -.035em; overflow-wrap: anywhere; }
    .score { font-size: 56px; font-weight: 800; color: var(--red); letter-spacing: -.04em; }
    .row { display: flex; justify-content: space-between; gap: 12px; font-size: 13px; margin: 18px 0 8px; }
    .row:first-child { margin-top: 0; }
    .track { height: 8px; background: #F3F3F3; border-radius: 8px; overflow: hidden; }
    .fill { height: 100%; background: var(--red); border-radius: 8px; }
    .st-key-gradcam img { width: 100%; max-height: 520px; object-fit: contain; border-radius: 14px; border: 1px solid var(--line); }
    .stApp [data-testid="stCaptionContainer"] p, .stApp [data-testid="stImageCaption"] { color: var(--muted); }

    .stApp [data-testid="stCaptionContainer"] { opacity: 1; }

    /* tentang model */
    .stat b { display: block; font-size: 30px; font-weight: 800; letter-spacing: -.03em; }
    .stat span { color: var(--muted); font-size: 13px; }
    .tags span { display: inline-block; border: 1px solid var(--line); border-radius: 8px; padding: 8px 14px;
                 margin: 0 8px 8px 0; font-size: 13px; font-weight: 600; }

    .footer { border-top: 1px solid var(--line); margin-top: 72px; padding-top: 28px; display: flex;
              flex-wrap: wrap; justify-content: space-between; gap: 20px; font-size: 13px; color: var(--muted); }
    .footer b { color: var(--ink); display: block; font-size: 15px; margin-bottom: 4px; }

    @keyframes fade { from { opacity: 0; transform: translateY(12px); } }
    @media (max-width: 900px) {
        .st-key-menu [role="radiogroup"] { justify-content: flex-start; gap: 18px; }
        .st-key-nav [data-testid="stColumn"] { min-width: 100% !important; }
        .st-key-hero [data-testid="stColumn"] { min-width: 100% !important; }
    }
    @media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
</style>
""", unsafe_allow_html=True)


def block(content):
    st.markdown(content, unsafe_allow_html=True)


def section(title, subtitle):
    block(f'<div class="section"><h2>{title}</h2><p>{subtitle}</p></div>')


def cards(items):
    block('<div class="grid">' + "".join(
        f'<div class="card"><i>{icon}</i><b>{title}</b><span>{text}</span></div>'
        for icon, title, text in items
    ) + '</div>')


def stats(items):
    block('<div class="grid">' + "".join(
        f'<div class="card stat"><b>{value}</b><span>{text}</span></div>'
        for text, value in items
    ) + '</div>')


def bars(items):
    """items: (nama, persentase atau None)"""
    rows = ""
    for name, value in items:
        shown = "Belum diisi" if value is None else f"{value:.2f}%"
        rows += (f'<div class="row"><b>{html.escape(name)}</b><span>{shown}</span></div>'
                 f'<div class="track"><div class="fill" style="width:{value or 0:.2f}%"></div></div>')
    block(f'<div class="result">{rows}</div>')


def hero_art():
    """Ilustrasi komponen: motherboard, CPU, GPU, RAM, dan keyboard."""
    pins = "".join(f'<rect x="{x}" y="300" width="6" height="12" fill="#DC2626"/>' for x in range(62, 182, 12))
    chips = "".join(f'<rect x="{x}" y="338" width="20" height="30" rx="3" fill="#171717"/>' for x in range(66, 180, 30))
    keys = "".join(
        f'<rect x="{250 + c * 27 + r * 6}" y="{330 + r * 24}" width="21" height="18" rx="4" '
        f'fill="{"#DC2626" if (r, c) in [(0, 0), (1, 8)] else "#fff"}" stroke="#D4D4D4"/>'
        for r in range(3) for c in range(10))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 440">
<circle cx="300" cy="210" r="200" fill="#FEF2F2"/>
<g stroke="#171717" stroke-width="2" fill="#fff">
<rect x="40" y="40" width="230" height="230" rx="14"/>
<rect x="80" y="72" width="90" height="90" rx="8"/>
<path d="M190 72v110M206 72v110M222 72v110M66 196h120M66 214h120" fill="none" stroke="#DC2626" stroke-width="6"/>
<rect x="206" y="204" width="44" height="44" rx="6" fill="#171717"/>
<rect x="320" y="52" width="150" height="150" rx="16" fill="#171717"/>
<rect x="348" y="80" width="94" height="94" rx="8" fill="#DC2626"/>
<rect x="250" y="222" width="270" height="86" rx="14"/>
<circle cx="316" cy="265" r="30"/><circle cx="398" cy="265" r="30"/>
<circle cx="316" cy="265" r="8" fill="#DC2626"/><circle cx="398" cy="265" r="8" fill="#DC2626"/>
<rect x="50" y="326" width="145" height="54" rx="6"/>
<rect x="238" y="318" width="300" height="94" rx="12" fill="#FAFAFA"/>
</g>
<text x="395" y="134" fill="#fff" font-family="sans-serif" font-size="22" font-weight="bold" text-anchor="middle">CPU</text>
<path d="M340 40v12M364 40v12M388 40v12M412 40v12M436 40v12M340 202v12M364 202v12M388 202v12M412 202v12M436 202v12" stroke="#171717" stroke-width="5"/>
<path d="M446 243h50M446 258h50M446 273h50M446 288h50" stroke="#171717" stroke-width="4"/>
{chips}<g transform="translate(0 80)">{pins}</g>{keys}
</svg>"""
    data = base64.b64encode(svg.encode()).decode()
    block(f'<img class="art" alt="Ilustrasi komponen komputer" src="data:image/svg+xml;base64,{data}">')


# ============================================================
# 3. LOAD MODEL DAN CLASS
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            f"File class_names.json tidak ditemukan: {CLASS_PATH}"
        )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    class_names = load_class_names()

except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()


# ============================================================
# 4. FUNGSI PREPROCESSING
# ============================================================

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image).astype("float32")
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# ============================================================
# 5. FUNGSI PREDIKSI
# ============================================================

def predict_image(image):
    image_array = preprocess_image(image)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "class": class_names[index],
            "confidence": float(predictions[index])
        })

    return results


# ============================================================
# 6. FUNGSI GRAD-CAM
# ============================================================

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sublayer in reversed(layer.layers):
                if isinstance(sublayer, tf.keras.layers.Conv2D):
                    return sublayer.name

    return None




def make_gradcam(image_array, model, class_index):
    """
    Membuat heatmap Grad-CAM menggunakan MobileNetV2.
    """

    # Ambil backbone MobileNetV2
    backbone = model.get_layer("mobilenetv2_1.00_224")

    # Ambil layer konvolusi terakhir
    last_conv_layer = backbone.get_layer("out_relu")

    # Model ekstraksi feature map dari backbone
    feature_model = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=last_conv_layer.output
    )

    # Layer classifier
    gap_layer = model.get_layer("global_average_pooling2d")
    dropout1 = model.get_layer("dropout")
    dense1 = model.get_layer("dense")
    dropout2 = model.get_layer("dropout_1")
    output_layer = model.get_layer("dense_1")

    # Jalankan preprocessing dan ekstraksi fitur
    with tf.GradientTape() as tape:

        # Augmentasi tidak diperlukan saat inferensi
        x = model.get_layer("data_augmentation")(
            image_array,
            training=False
        )

        # Preprocessing MobileNetV2
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

        # Feature map
        conv_outputs = feature_model(
            x,
            training=False
        )

        tape.watch(conv_outputs)

        # Classifier
        x = gap_layer(conv_outputs)
        x = dropout1(x, training=False)
        x = dense1(x)
        x = dropout2(x, training=False)
        predictions = output_layer(x)

        loss = predictions[:, class_index]

    # Gradien
    gradients = tape.gradient(loss, conv_outputs)

    if gradients is None:
        raise ValueError("Gradien Grad-CAM tidak berhasil dihitung.")

    # Global average pooling pada gradien
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    # Ambil feature map gambar pertama
    conv_outputs = conv_outputs[0]

    # Hitung heatmap
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # Normalisasi
    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        max_value + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()

def overlay_gradcam(image, heatmap):
    original = np.array(image.convert("RGB"))

    heatmap = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    heatmap = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    result = cv2.addWeighted(
        original,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    return result


# ============================================================
# 7. NAVIGASI
# ============================================================

def go(page):
    st.session_state.menu = page


def remove_image():
    st.session_state.upload_id += 1


st.session_state.setdefault("upload_id", 0)

with st.container(key="nav"):
    nav_brand, nav_menu, nav_button = st.columns([3, 5, 2], vertical_alignment="center")

    with nav_brand:
        block(f'<div class="brand"><img src="{LOGO_DATA_URI}" alt="Logo PC Identification">'
              'PC Identification</div>')

    with nav_menu:
        menu = st.radio(
            "Menu utama",
            ["Beranda", "Identifikasi", "Tentang Model"],
            horizontal=True,
            key="menu",
            label_visibility="collapsed"
        )

    with nav_button:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.button("Mulai Identifikasi", key="nav_start", type="primary",
                      on_click=go, args=("Identifikasi",))


# ============================================================
# 8. BERANDA
# ============================================================

if menu == "Beranda":

    with st.container(key="hero"):
        hero_text, hero_image = st.columns([6, 5], gap="large", vertical_alignment="center")

        with hero_text:
            block('<div class="hero"><h1>Dari Gambar Menjadi Informasi <em>: Identifikasi Komponen Komputer.</em></h1>'
                  '<p class="lead">Unggah foto komponen perangkat komputer, lalu model Deep Learning '
                  'berbasis MobileNetV2 akan mengidentifikasi jenisnya dari 14 kategori.</p></div>')

            with st.container(horizontal=True):
                st.button("Mulai Identifikasi", key="hero_start", type="primary",
                          on_click=go, args=("Identifikasi",))
                st.button("Pelajari Teknologi", on_click=go, args=("Tentang Model",))

        with hero_image:
            hero_art()

    section("Keunggulan", "Tiga hal utama yang ditawarkan aplikasi ini.")
    cards([
        ("◎", "Identifikasi Otomatis", "Mengenali komponen komputer melalui gambar."),
        ("◇", "Deep Learning", "Menggunakan teknologi CNN dan MobileNetV2."),
        ("▣", "Grad-CAM", "Menampilkan area gambar yang berpengaruh terhadap hasil klasifikasi model."),
    ])

    section("Cara Kerja", "Cukup tiga langkah sederhana.")
    cards([
        ("1", "Unggah foto", "Unggah foto komponen komputer."),
        ("2", "Analisis Gambar", "Sistem menganalisis gambar untuk mengenali jenis komponen komputer."),
        ("3", "Lihat hasil", "Hasil identifikasi ditampilkan."),
    ])


# ============================================================
# 9. HALAMAN IDENTIFIKASI
# ============================================================

elif menu == "Identifikasi":

    block('<div class="title"><h1>Identifikasi Komponen</h1>'
          '<p>Unggah gambar komponen komputer dan biarkan sistem mengenalinya secara otomatis.</p></div>')

    col_upload, col_preview = st.columns(2, gap="large")

    with col_upload:

        uploaded_file = st.file_uploader(
            "Pilih gambar komponen komputer",
            type=["jpg", "jpeg", "png"],
            key=f"upload_{st.session_state.upload_id}",
            label_visibility="collapsed"
        )

        st.caption(
            "Gunakan gambar yang jelas dan objek terlihat utuh "
            "agar hasil identifikasi lebih baik."
        )

        show_gradcam = st.checkbox("Tampilkan visualisasi Grad-CAM", value=True)

        predict_button = st.button("Identifikasi Komponen", type="primary", width="stretch")

    with col_preview:

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")

            with st.container(key="preview"):
                st.image(image, width="stretch")

            st.button("Hapus Gambar", on_click=remove_image, width="stretch")

        else:
            block('<div class="empty">Pratinjau gambar akan tampil di sini</div>')

    # ========================================================
    # 10. HASIL IDENTIFIKASI
    # ========================================================

    if predict_button:

        if uploaded_file is None:
            st.warning("Silakan upload gambar terlebih dahulu.")

        else:
            with st.spinner("Sistem sedang menganalisis gambar..."):

                image = Image.open(uploaded_file).convert("RGB")

                predictions = predict_image(image)

                best_prediction = predictions[0]

                confidence = best_prediction["confidence"]

                result_col1, result_col2 = st.columns(2, gap="large")

                with result_col1:

                    block('<div class="label">Hasil Identifikasi</div>')
                    block(
                        '<div class="result"><small>Komponen terdeteksi</small>'
                        f'<div class="name">{html.escape(best_prediction["class"].upper())}</div>'
                        f'<div class="score">{confidence * 100:.2f}%</div>'
                        '<small>Confidence</small></div>'
                    )

                    if confidence < 0.50:
                        st.warning(
                            "Tingkat keyakinan model masih rendah. "
                            "Periksa kembali gambar atau coba gambar lain."
                        )

                with result_col2:

                    block('<div class="label">Top 3 Prediksi</div>')
                    bars([(item["class"].upper(), item["confidence"] * 100) for item in predictions])

                # ====================================================
                # 11. GRAD-CAM
                # ====================================================

                if show_gradcam:

                    block('<div class="label">Visualisasi Grad-CAM</div>')

                    image_array = preprocess_image(image)

                    heatmap = make_gradcam(
                        image_array,
                        model,
                        class_names.index(best_prediction["class"])
                    )

                    gradcam_image = overlay_gradcam(image, heatmap)

                    grad_col1, grad_col2 = st.container(key="gradcam").columns(2)

                    with grad_col1:
                        st.image(image, caption="Gambar Asli", width="stretch")

                    with grad_col2:
                        st.image(gradcam_image, caption="Visualisasi Grad-CAM", width="stretch")

                    st.caption(
                        "Area berwarna menunjukkan bagian gambar "
                        "yang berkontribusi terhadap prediksi model. "
                        "Grad-CAM merupakan visualisasi interpretasi, "
                        "bukan bukti pasti alasan model mengambil keputusan."
                    )

# ============================================================
# 12. HALAMAN TENTANG MODEL
# ============================================================

elif menu == "Tentang Model":

    block("""
<style>
    .legend { display: flex; gap: 20px; font-size: 13px; font-weight: 600; margin-bottom: 24px; }
    .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; }
    .cnn { background: #C4C4C4; }
    .mob { background: #DC2626; }
    .panel { border: 1px solid #EAEAEA; border-radius: 14px; padding: 26px; overflow-x: auto; }
    .chart { display: flex; align-items: flex-end; gap: 12px; height: 290px; }
    .chart.wide { min-width: 820px; }
    .group { flex: 1; height: 100%; display: flex; flex-direction: column; }
    .cols { flex: 1; display: flex; align-items: flex-end; justify-content: center; gap: 6px;
            border-bottom: 1px solid #EAEAEA; }
    .col { width: 38%; max-width: 56px; border-radius: 6px 6px 0 0; position: relative; }
    .wide .col { max-width: 22px; }
    .col span { position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
                font-size: 12px; font-weight: 700; padding-bottom: 4px; white-space: nowrap; }
    .wide .col span { font-size: 10px; }
    .axis { text-align: center; font-size: 12px; color: #6B6B6B; padding-top: 10px; }
    .table-wrap { border: 1px solid #EAEAEA; border-radius: 14px; overflow-x: auto; margin-top: 16px; }
    .table-wrap table { width: 100%; border-collapse: collapse; margin: 0; font-size: 14px; }
    .table-wrap th, .table-wrap td { border: 0; border-bottom: 1px solid #F1F1F1; padding: 13px 20px;
                                     text-align: right; color: #171717; }
    .table-wrap th { background: #FAFAFA; color: #6B6B6B; font-size: 12px; font-weight: 700; }
    .table-wrap th:first-child, .table-wrap td:first-child { text-align: left; font-weight: 600; }
    .table-wrap td:nth-child(3) { color: #DC2626; font-weight: 800; }
    .table-wrap tr:last-child td { border-bottom: 0; }
    .table-wrap tbody tr:hover { background: #FEF2F2; }
</style>
""")

    def persen(nilai, desimal=2):
        return f"{nilai:.{desimal}f}%".replace(".", ",")

    def grafik(labels, cnn, mobilenet, desimal=2, lebar=""):
        groups = ""
        for name, a, b in zip(labels, cnn, mobilenet):
            groups += (
                '<div class="group"><div class="cols">'
                f'<div class="col cnn" style="height:{a * 0.9}%"><span>{a:.{desimal}f}</span></div>'
                f'<div class="col mob" style="height:{b * 0.9}%"><span>{b:.{desimal}f}</span></div>'
                f'</div><div class="axis">{name}</div></div>'
            )
        block(
            '<div class="panel">'
            '<div class="legend"><div><i class="cnn"></i>CNN</div>'
            '<div><i class="mob"></i>MobileNetV2</div></div>'
            f'<div class="chart {lebar}">{groups}</div></div>'
        )

    def tabel(headers, rows):
        head = "".join(f"<th>{h}</th>" for h in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
            for row in rows
        )
        block(f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
              f'<tbody>{body}</tbody></table></div>')

    block(
        '<div class="title">'
        '<h1>Evaluasi dan Perbandingan Model</h1>'
        '<p>Perbandingan performa CNN dan MobileNetV2 '
        'berdasarkan hasil pengujian pada data testing.</p>'
        '</div>'
    )

    # DATA HASIL EVALUASI
    cnn_metrics = {"Accuracy": 39.00, "Precision": 39.97, "Recall": 39.19, "F1-Score": 37.41}
    mobilenet_metrics = {"Accuracy": 73.60, "Precision": 74.77, "Recall": 72.88, "F1-Score": 72.76}
    metrics = list(cnn_metrics)

    section("Informasi Pengujian", "Kedua model diuji menggunakan dataset testing yang sama.")
    stats([
        ("Data Training", "2.289"),
        ("Data Validation", "490"),
        ("Data Testing", "500"),
        ("Jumlah Kelas", "14")
    ])

    section("Model yang Digunakan", "Dua pendekatan deep learning untuk klasifikasi gambar.")
    cards([
        ("C", "Convolutional Neural Network (CNN)",
         "Model CNN yang dibangun dari awal (from scratch). "
         "Model mempelajari fitur visual gambar melalui "
         "lapisan convolution, pooling, dan fully connected."),
        ("M", "MobileNetV2",
         "Model CNN dengan bobot pretrained ImageNet "
         "menggunakan pendekatan transfer learning. "
         "Backbone digunakan untuk mengekstraksi fitur "
         "dan classifier untuk mengenali 14 kelas komponen.")
    ])

    section("Grafik Perbandingan Model", "Accuracy, precision, recall, dan F1-Score (%).")
    grafik(metrics, cnn_metrics.values(), mobilenet_metrics.values())

    section("Tabel Perbandingan", "Nilai evaluasi kedua model secara berdampingan.")
    tabel(
        ["Metrik", "CNN", "MobileNetV2", "Selisih (poin)"],
        [(m, persen(cnn_metrics[m]), persen(mobilenet_metrics[m]),
          f"+{mobilenet_metrics[m] - cnn_metrics[m]:.2f}".replace(".", ","))
         for m in metrics]
    )

    # HASIL PER KELAS
    kelas = [
        "Cables", "Case", "CPU", "GPU", "HDD", "Headset", "Keyboard",
        "Microphone", "Monitor", "Motherboard", "Mouse", "RAM", "Speakers", "Webcam"
    ]
    cnn_kelas = [15, 37, 27, 16, 34, 31, 49, 34, 53, 44, 36, 56, 44, 47]
    mobilenet_kelas = [71, 63, 64, 56, 83, 75, 80, 73, 74, 60, 85, 78, 84, 72]

    section("Evaluasi Berdasarkan Kelas", "Perbandingan F1-Score (%) pada masing-masing dari 14 kelas.")
    grafik(kelas, cnn_kelas, mobilenet_kelas, desimal=0, lebar="wide")
    tabel(
        ["Kelas", "CNN", "MobileNetV2", "Selisih (poin)"],
        [(k, f"{a}%", f"{b}%", f"{b - a:+d}")
         for k, a, b in zip(kelas, cnn_kelas, mobilenet_kelas)]
    )

    section("Riwayat Pelatihan", "Informasi hasil terbaik selama proses training.")
    tabel(
        ["Informasi", "CNN", "MobileNetV2"],
        [("Epoch terbaik", "19", "6"),
         ("Validation Accuracy", "32,86%", "75,10%"),
         ("Validation Loss", "2,0076", "0,9216")]
    )
    st.caption(
        "Catatan: hasil training dan validation berbeda dari hasil "
        "evaluasi testing. Nilai testing digunakan untuk perbandingan "
        "performa akhir kedua model."
    )

    section("Kesimpulan Perbandingan", "Ringkasan hasil eksperimen kedua model.")
    improvement = mobilenet_metrics["Accuracy"] - cnn_metrics["Accuracy"]
    selisih = f"{improvement:.2f}".replace(".", ",")

    paragraf = [
        "Penelitian ini dilakukan untuk mengidentifikasi 14 jenis komponen "
        "perangkat komputer menggunakan metode deep learning berbasis "
        "klasifikasi citra. Dataset yang digunakan terdiri dari 3.279 gambar "
        "yang dibagi menjadi 2.289 gambar training, 490 gambar validation, "
        "dan 500 gambar testing. Dalam eksperimen ini, dua model digunakan, "
        "yaitu Convolutional Neural Network (CNN) yang dibangun dari awal "
        "(from scratch) dan MobileNetV2 yang memanfaatkan bobot pretrained "
        "ImageNet dengan pendekatan transfer learning.",

        "Berdasarkan hasil pengujian pada data testing, model CNN memperoleh "
        "accuracy sebesar 39,00%, precision 39,97%, recall 39,19%, dan "
        "F1-Score 37,41%. Sementara itu, MobileNetV2 memperoleh accuracy "
        "sebesar 73,60%, precision 74,77%, recall 72,88%, dan F1-Score "
        "72,76%. Hasil tersebut menunjukkan bahwa MobileNetV2 unggul pada "
        "seluruh metrik evaluasi dengan peningkatan accuracy sebesar "
        f"{selisih} poin dibandingkan model CNN. Keunggulan MobileNetV2 juga "
        "terlihat pada evaluasi F1-Score di 14 kelas komponen, meskipun "
        "tingkat keberhasilannya masih bervariasi pada setiap kelas.",

        "Dari hasil perbandingan tersebut, MobileNetV2 menunjukkan performa "
        "yang lebih baik dalam mengenali komponen perangkat komputer pada "
        "dataset yang digunakan. Pemanfaatan transfer learning membantu "
        "model memperoleh fitur visual yang lebih representatif dibandingkan "
        "CNN yang dilatih dari awal pada eksperimen ini. Dengan demikian, "
        "MobileNetV2 menjadi model terbaik dari dua model yang diuji dan "
        "digunakan sebagai model utama pada aplikasi identifikasi komponen "
        "komputer."
    ]

    # HTML disusun tanpa indentasi agar tidak dibaca Markdown sebagai blok kode
    block(
        '<style>'
        '.kesimpulan { display: flex; flex-wrap: wrap; border: 1px solid #EAEAEA; border-radius: 14px; overflow: hidden; }'
        '.kes-ringkas { flex: 1 1 260px; background: #FEF2F2; border-left: 4px solid #DC2626; padding: 32px; }'
        '.kes-ringkas small { display: block; color: #6B6B6B; font-size: 13px; }'
        '.kes-ringkas .name { margin-bottom: 24px; }'
        '.kes-teks { flex: 3 1 420px; padding: 32px; }'
        '.stApp .kes-teks p { font-size: 15px; line-height: 1.85; margin: 0 0 16px; }'
        '.stApp .kes-teks p:last-child { margin-bottom: 0; }'
        '</style>'
        '<div class="kesimpulan">'
        '<div class="kes-ringkas">'
        '<small>Model dengan performa terbaik</small><div class="name">MobileNetV2</div>'
        f'<div class="score">+{selisih}</div><small>poin accuracy dibandingkan CNN</small>'
        '</div>'
        '<div class="kes-teks">' + "".join(f"<p>{p}</p>" for p in paragraf) + '</div>'
        '</div>'
    )


# ============================================================
# 13. FOOTER
# ============================================================

block(
    '<div class="footer">'
    '<div><b>PC Identification</b>Aplikasi berbasis Deep Learning untuk mengidentifikasi komponen perangkat komputer melalui gambar.</div>'
    '<div><b>Teknologi</b>CNN · MobileNetV2 · TensorFlow · Streamlit · Grad-CAM</div>'
    '<div>© 2026 UAP - Deep Learning Project</div>'
    '</div>'
)