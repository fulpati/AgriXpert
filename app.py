import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
from class_names import class_names
import os
from googletrans import Translator
import base64

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="AgriXpert AI",
    page_icon="🌾",
    layout="wide"
)

def get_base64(file_path):
    if not os.path.exists(file_path):
        st.error(f"Background image not found: {file_path}")
        return ""

    with open(file_path, "rb") as f:
        data = f.read()

    return base64.b64encode(data).decode()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

bg_path = os.path.join(BASE_DIR, "assets", "bg_img.png")

print("BG PATH:", bg_path)

bg = get_base64(r"F:\agrixpert_final\assests\bg_img.png")

# ---------------------------------------------------
# GLOBAL CSS
# ---------------------------------------------------

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600;700&family=Jost:wght@300;400;500;600&display=swap');

/* ── Hide Streamlit chrome ── */
header {{visibility: hidden;}}
[data-testid="stToolbar"] {{display: none;}}
[data-testid="collapsedControl"] {{display: none;}}
footer {{visibility: hidden;}}

/* ── Background image pinned full screen ── */
.stApp {{
    background-image: url("data:image/png;base64,{bg}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
    min-height: 100vh;
}}

/* ── GLASS as a fixed full-viewport layer (always covers everything) ── */
.stApp {{
    position: relative;
    overflow-x: hidden;
}}

.stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    background: rgba(5, 20, 10, 0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    z-index: 0;
    pointer-events: none;
}}

/* ── Strip backgrounds from ALL Streamlit wrappers so glass shows through ── */
.stApp > div,
.appview-container,
.appview-container > section,
section[data-testid="stMain"],
section[data-testid="stMain"] > div,
section[data-testid="stMain"] > div > div,
.main,
.main > div {{
    background: transparent !important;
}}

/* ── Content sits on top of the fixed glass ── */
.main > .block-container {{
    position: relative;
    z-index: 1;
    background: transparent !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    padding: 52px 72px 120px 72px !important;
    border-radius: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    box-sizing: border-box;
}}

/* ── Global font ── */
html, body, * {{
    font-family: 'Jost', sans-serif !important;
}}

/* ── Title ── */
h1 {{
    font-family: 'Cormorant Garamond', serif !important;
    text-align: center;
    font-size: 88px !important;
    font-weight: 700 !important;
    color: #e8f5e2 !important;
    letter-spacing: 2px;
    text-shadow: 0 4px 28px rgba(0,0,0,0.6);
    margin-bottom: 4px;
    line-height: 1.15;
}}

/* ── Section headings ── */
h2 {{
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 36px !important;
    font-weight: 600 !important;
    color: #c8e6c9 !important;
    letter-spacing: 0.4px;
    margin-top: 24px;
}}

h3 {{
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 26px !important;
    font-weight: 600 !important;
    color: #b2dfb4 !important;
    letter-spacing: 0.3px;
}}

/* ── Body text ── */
p, label, span, li {{
    color: #dceede !important;
    font-size: 16px !important;
    line-height: 1.75 !important;
    font-family: 'Jost', sans-serif !important;
}}

div:not(.main-title) {{
    color: #dceede !important;
    font-size: 16px !important;
    line-height: 1.75 !important;
    font-family: 'Jost', sans-serif !important;
}}

/* ── Main title ── */
.main-title {{
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    text-align: center !important;
    font-size: 72px !important;
    font-weight: 700 !important;
    color: #e8f5e2 !important;
    letter-spacing: 2px !important;
    text-shadow: 0 4px 28px rgba(0,0,0,0.6) !important;
    margin-bottom: 4px !important;
    line-height: 1.1 !important;
}}

/* ── Subtitle under title ── */
.subtitle {{
    text-align: center !important;
    font-size: 13px !important;
    color: #9ecfa8 !important;
    margin-top: 6px !important;
    margin-bottom: 36px !important;
    letter-spacing: 3px !important;
    text-transform: uppercase !important;
    font-weight: 300 !important;
    display: block !important;
    width: 100% !important;
}}

/* ── Accent divider ── */
.section-divider {{
    width: 64px;
    height: 2px;
    background: linear-gradient(90deg, #52b788, transparent);
    margin: 6px 0 28px 0;
    border-radius: 2px;
}}

/* ── Disease info labels ── */
.info-label {{
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 20px !important;
    font-weight: 600 !important;
    color: #95d5a4 !important;
    margin-top: 22px !important;
    margin-bottom: 2px !important;
    display: block;
}}

/* ── Top predictions ── */
.prediction-item {{
    font-size: 19px !important;
    font-family: 'Jost', sans-serif !important;
    color: #e0f5e4 !important;
    padding: 10px 0;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    line-height: 1.5 !important;
}}

.prediction-item strong {{
    font-size: 19px !important;
    color: #74c69d !important;
    font-weight: 600 !important;
}}

/* ── Kill subtitle highlight / blue box ── */
.subtitle {{
    background: transparent !important;
    box-shadow: none !important;
    -webkit-box-decoration-break: none !important;
    border: none !important;
    padding: 0 !important;
}}

/* ── Strip blue Streamlit title wrapper background ── */
[data-testid="stMarkdownContainer"] {{
    background: transparent !important;
    box-shadow: none !important;
    border: none !important;
}}

/* ── Kill rogue divider bars ── */
[data-testid="stMarkdownContainer"] hr {{ display: none !important; }}
.stMarkdown hr {{ display: none !important; }}
.element-container:empty {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    background: rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 5px 6px;
    gap: 4px;
    border-bottom: none !important;
    margin-top: 18px;
    margin-bottom: 36px;
}}

.stTabs [data-baseweb="tab"] {{
    font-family: 'Jost', sans-serif !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    color: #99c9a5 !important;
    border-radius: 10px;
    padding: 10px 30px;
    border: none !important;
    background: transparent !important;
    transition: all 0.22s ease;
    letter-spacing: 0.3px;
}}

.stTabs [aria-selected="true"] {{
    color: #ffffff !important;
    background: rgba(45, 106, 79, 0.80) !important;
    border-bottom: none !important;
    box-shadow: 0 3px 14px rgba(45,106,79,0.45);
}}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* ── Uploaded image: capped size ── */
[data-testid="stImage"] img {{
    max-height: 320px !important;
    width: auto !important;
    object-fit: contain;
    border-radius: 12px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
    display: block;
    margin: 0 auto;
}}

/* ── Upload box ── */
[data-testid="stFileUploader"] {{
    background: rgba(255,255,255,0.03) !important;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid rgba(255,255,255,0.12);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
}}

[data-testid="stFileUploadDropzone"] {{
    background: rgba(0,0,0,0.12) !important;
    border: 1px dashed rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #dceede !important;
}}

/* ── Buttons ── */
.stButton > button {{
    background: linear-gradient(135deg, #2d6a4f 0%, #40916c 100%);
    color: #ffffff !important;
    border-radius: 10px;
    border: none;
    padding: 11px 30px;
    font-family: 'Jost', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    letter-spacing: 2px;
    box-shadow: 0 4px 18px rgba(45,106,79,0.50);
    transition: all 0.22s ease;
    text-transform: uppercase;
}}

.stButton > button:hover {{
    background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
    transform: translateY(-2px);
    box-shadow: 0 7px 22px rgba(45,106,79,0.60);
}}

/* ── Selectbox ── */
div[data-baseweb="select"] > div {{
    background: rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.20) !important;
    color: #dceede !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="select"] div {{
    color: #dceede !important;
    background: transparent !important;
    font-family: 'Jost', sans-serif !important;
}}

ul[role="listbox"] {{
    background: #0e2d1a !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
}}

ul[role="listbox"] li {{
    color: #dceede !important;
    font-family: 'Jost', sans-serif !important;
}}

ul[role="listbox"] li:hover {{
    background: rgba(45,106,79,0.55) !important;
}}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {{
    background: linear-gradient(90deg, #40916c, #74c69d) !important;
}}

/* ── Alert boxes ── */
[data-testid="stAlert"] {{
    border-radius: 12px !important;
    border: none !important;
    background: rgba(255,255,255,0.08) !important;
}}

[data-testid="stAlert"] p {{
    font-size: 15px !important;
    font-weight: 500 !important;
}}

/* ── Lists ── */
ul, ol {{ padding-left: 22px; }}
ul li, ol li {{
    color: #d0e8d4 !important;
    margin-bottom: 6px;
    font-size: 16px !important;
}}

/* ── HR ── */
hr {{
    border: none;
    border-top: 1px solid rgba(255,255,255,0.12);
    margin: 32px 0;
}}

/* ── Image caption ── */
[data-testid="caption"] {{
    color: #88bb94 !important;
    font-size: 13px !important;
    font-style: italic;
    text-align: center;
}}

/* ── Spinner ── */
[data-testid="stSpinner"] > div {{
    color: #74c69d !important;
}}

/* ── Input fields ── */
input, textarea {{
    color: #dceede !important;
    background: rgba(255,255,255,0.09) !important;
    border-radius: 8px !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    font-family: 'Jost', sans-serif !important;
}}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.markdown("""
<div class="main-title">🌿AgriXpert AI</div>

""", unsafe_allow_html=True)

# ---------------------------------------------------
# NAVIGATION TABS
# ---------------------------------------------------

tabs = st.tabs(["🏠 Home", "🔬 Detect Disease", "📘 About"])

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

@st.cache_resource
def load_model():
    model_path = os.path.join(os.getcwd(), "cnn", "trained_plant_disease_model.keras")
    model = tf.keras.models.load_model(model_path)
    return model

model = load_model()

# ---------------------------------------------------
# LOAD DISEASE JSON
# ---------------------------------------------------

with open("disease_info.json", "r") as f:
    disease_db = json.load(f)

# ---------------------------------------------------
# TRANSLATOR
# ---------------------------------------------------

translator = Translator()

def translate_text(text, lang):
    try:
        return translator.translate(text, dest=lang).text
    except:
        return "Translation not available"

# ===================================================
# HOME PAGE
# ===================================================

with tabs[0]:

    st.markdown("## AI-Powered Plant Disease Detection")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.write(
        "AgriXpert AI helps farmers detect plant diseases instantly using deep learning. "
        "Simply upload a photo of a leaf and receive an instant, accurate diagnosis."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Features")
        st.markdown("""
- Detect **38 plant diseases**
- CNN-based deep learning model
- Detailed disease explanation
- Treatment & prevention tips
- Multi-language support
""")

    with col2:
        st.markdown("### How It Works")
        st.markdown("""
1. Upload a clear leaf image
2. AI analyzes the leaf pattern
3. Disease prediction appears instantly
4. Read treatment recommendations
""")

# ===================================================
# DETECT PAGE
# ===================================================

with tabs[1]:

    st.markdown("## 🔬 Detect Plant Disease")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:
            display_img = image.copy()
            display_img.thumbnail((400, 320), Image.LANCZOS)
            st.image(display_img, caption="Uploaded Leaf Image")

        img = image.resize((128, 128))
        img_array = np.array(img).astype("float32")
        img_array = np.expand_dims(img_array, axis=0)

        with st.spinner("Analyzing leaf with AI model..."):
            prediction = model.predict(img_array)[0]

        top_indices = prediction.argsort()[-3:][::-1]
        top_values = prediction[top_indices]
        top_values = top_values / np.sum(top_values)

        with col2:
            st.markdown("### Top Predictions")
            for i, idx in enumerate(top_indices):
                name = class_names[idx].replace("___", " ").replace("_", " ")
                conf = top_values[i] * 100
                st.markdown(
                    f'<div class="prediction-item"><strong>{i+1}.</strong> {name} &nbsp;—&nbsp; {conf:.2f}%</div>',
                    unsafe_allow_html=True
                )

        predicted_index = top_indices[0]
        confidence = prediction[predicted_index] * 100

        if confidence > 80:
            st.success("High confidence prediction ✅")
        elif confidence > 50:
            st.warning("Moderate confidence prediction ⚠")
        else:
            st.error("Low confidence prediction ❌")

        disease = class_names[predicted_index]
        parts = disease.split("___")
        plant = parts[0].replace("_", " ")
        disease_name = parts[1].replace("_", " ")

        if plant.lower() in disease_name.lower():
            disease_clean = disease_name.title()
        else:
            disease_clean = f"{plant} {disease_name}".title()

        st.markdown(f"### Detected Disease: {disease_clean}")
        st.write(f"Confidence: **{confidence:.2f}%**")
        st.progress(float(confidence) / 100)

        key = disease.replace("___", " ").replace("_", " ").replace("(", "").replace(")", "").strip()

        def normalize(s):
            return s.lower().replace("(", "").replace(")", "").strip()

        info = None
        for k in disease_db.keys():
            if normalize(k) == normalize(key):
                info = disease_db[k]
                break

        if info is None:
            info = {
                "description": "Information not available.",
                "symptoms": "Not available.",
                "treatment": "Not available.",
                "prevention": "Not available."
            }

        st.markdown("### 🌐 Translate Results")

        language = st.selectbox(
            "Choose Output Language",
            ["English", "Telugu", "Hindi"]
        )

        translate_button = st.button("🌍 Translate Results")

        lang_code = "en"
        if language == "Telugu":
            lang_code = "te"
        elif language == "Hindi":
            lang_code = "hi"

        st.markdown("### 🧾 Disease Information")

        st.markdown('<span class="info-label">📝 Description</span>', unsafe_allow_html=True)
        st.write(translate_text(info["description"], lang_code) if translate_button and lang_code != "en" else info["description"])

        st.markdown('<span class="info-label">⚠ Symptoms</span>', unsafe_allow_html=True)
        st.write(translate_text(info["symptoms"], lang_code) if translate_button and lang_code != "en" else info["symptoms"])

        st.markdown('<span class="info-label">💊 Treatment</span>', unsafe_allow_html=True)
        st.write(translate_text(info["treatment"], lang_code) if translate_button and lang_code != "en" else info["treatment"])

        st.markdown('<span class="info-label">🛡 Prevention</span>', unsafe_allow_html=True)
        st.write(translate_text(info["prevention"], lang_code) if translate_button and lang_code != "en" else info["prevention"])

# ===================================================
# ABOUT PAGE
# ===================================================

with tabs[2]:

    st.markdown("## 📘 About AgriXpert AI")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.write(
        "AgriXpert AI is a deep learning based system for plant disease detection, "
        "designed to assist farmers in identifying crop diseases early and reducing agricultural losses."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Dataset")
        st.markdown("""
- 70,000+ plant images
- 38 disease classes
- Image size: 128×128
""")

    with col2:
        st.markdown("### Model")
        st.markdown("""
- Convolutional Neural Network
- TensorFlow / Keras
- High accuracy classification
""")

    with col3:
        st.markdown("### Goal")
        st.markdown("""
- Early disease detection
- Reduce crop loss
- Support farmers with AI
""")

    st.markdown("""
<div style="margin-top: 80px;">
<hr style="border-color: rgba(255,255,255,0.12);">
<center style="color:#88bb94; font-size:14px; letter-spacing:1.5px; font-family:'Jost',sans-serif; padding: 18px 0 8px 0;">
AgriXpert AI &nbsp;•&nbsp; Plant Disease Detection System 🌿<br>
Built using TensorFlow, Streamlit and Deep Learning
</center>
</div>
""", unsafe_allow_html=True)