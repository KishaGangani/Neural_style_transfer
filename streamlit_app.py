import base64
import html
import io
import os
import re
import torch
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from torchvision import transforms

# Import your existing AdaIN code (unchanged)
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization, calc_mean_std


# ---------------------------------------------------------------------------
# Configuration (matching app.py)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

st.set_page_config(
    page_title='AdaIN Style Transfer',
    layout='wide',
    initial_sidebar_state='collapsed',
)


# ---------------------------------------------------------------------------
# Model loading & core AdaIN logic (identical to app.py)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = VGGEncoder(os.path.join(BASE_DIR, 'vgg_normalized.pth')).to(device)
    decoder = Decoder().to(device)
    decoder.load_state_dict(
        torch.load(
            os.path.join(BASE_DIR, 'experiments', 'big_dataset', 'decoder_5.pth'),
            map_location=device
        )
    )

    encoder.eval()
    decoder.eval()
    return encoder, decoder, device


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def secure_filename_compat(filename):
    name = os.path.basename(filename)
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._')
    return name or 'image.png'


def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    content_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])

    style_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])
    content_image = content_transform(content_image).unsqueeze(0).to(device)
    style_image = style_transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_image, is_test=True)
        style_feats = encoder(style_image, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

    return stylized_image


def save_image(image, path):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    image.save(path)


def tensor_to_pil(image):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    return transforms.ToPILImage()(image)


def bytes_to_data_uri(data, filename):
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else 'png'
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else 'image/png'
    encoded = base64.b64encode(data).decode('utf-8')
    return f"data:{mime};base64,{encoded}"


def pil_to_bytes(pil_image, filename):
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else 'png'
    fmt = 'JPEG' if ext in ('jpg', 'jpeg') else 'PNG'
    mime = 'image/jpeg' if fmt == 'JPEG' else 'image/png'
    buf = io.BytesIO()
    pil_image.save(buf, format=fmt)
    return buf.getvalue(), mime


# ---------------------------------------------------------------------------
# Styling & assets (matching templates/index.html)
# ---------------------------------------------------------------------------
CSS = """
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
<style>
/* Hide Streamlit default chrome */
header[data-testid="stHeader"],
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
}

/* Base App Background */
html, body, .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #0f172a !important;
    color: #e2e8f0 !important;
    background-image:
        linear-gradient(rgba(15, 23, 42, 0.9), rgba(15, 23, 42, 0.95)),
        url('https://images.unsplash.com/photo-1620641788421-7a1c342ea42e?q=80&w=1974&auto=format&fit=crop') !important;
    background-size: cover !important;
    background-attachment: fixed !important;
    background-position: center !important;
    min-height: 100vh !important;
    overflow-x: hidden;
}

.stApp > div,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: transparent !important;
}

.block-container {
    max-width: 1320px !important;
    padding: 0 1.5rem 0 1.5rem !important;
    position: relative;
    z-index: 2;
}

/* Keep the component iframe invisible */
iframe[title="streamlit_components_v1.html"],
[data-testid="stIFrame"] {
    height: 0 !important;
    min-height: 0 !important;
    border: none !important;
    position: fixed !important;
    top: -100px !important;
    pointer-events: none !important;
}

/* Ambient Orbs */
.orb {
    position: fixed;
    border-radius: 50%;
    filter: blur(100px);
    z-index: 0;
    opacity: 0.4;
    animation: floatOrb 15s infinite ease-in-out alternate;
    pointer-events: none;
}
.orb-1 { top: -10%; left: -10%; width: 600px; height: 600px; background: radial-gradient(circle, #4f46e5, transparent 70%); }
.orb-2 { bottom: -10%; right: -10%; width: 500px; height: 500px; background: radial-gradient(circle, #c084fc, transparent 70%); animation-delay: -5s; }
.orb-3 { top: 40%; left: 40%; width: 300px; height: 300px; background: radial-gradient(circle, #f472b6, transparent 70%); animation-delay: -10s; opacity: 0.2; }
@keyframes floatOrb {
    0% { transform: translate(0, 0) scale(1); }
    100% { transform: translate(50px, 50px) scale(1.1); }
}

/* Scanline Effect */
.scanlines {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: linear-gradient(to bottom, rgba(255,255,255,0), rgba(255,255,255,0) 50%, rgba(0,0,0,0.2) 50%, rgba(0,0,0,0.2));
    background-size: 100% 4px;
    z-index: 9998;
    pointer-events: none;
    opacity: 0.6;
}

/* Background Canvas */
#neuralCanvas {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    z-index: 0;
    pointer-events: none;
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 10px; }
::-webkit-scrollbar-track { background: #0f172a; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 5px; }
::-webkit-scrollbar-thumb:hover { background: #818cf8; }

/* Navbar Styles */
.nst-navbar {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    z-index: 1030;
    background: rgba(15, 23, 42, 0.8);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    padding: 0.65rem 0;
}
.nst-navbar-inner {
    max-width: 1320px;
    margin: 0 auto;
    padding: 0 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
}
.nst-navbar-brand {
    font-family: 'Orbitron', sans-serif;
    font-weight: 700;
    font-size: 1.5rem;
    background: linear-gradient(to right, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-decoration: none !important;
    display: inline-flex;
    align-items: center;
}
.nst-navbar-brand i {
    -webkit-text-fill-color: #818cf8;
    margin-right: 0.5rem;
}
.nst-nav-right {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.25rem;
}
.nst-nav-link {
    color: #e2e8f0 !important;
    font-weight: 500;
    margin-left: 1rem;
    text-decoration: none !important;
    transition: color 0.3s;
    position: relative;
    padding: 0.4rem 0.25rem;
    font-size: 0.95rem;
}
.nst-nav-link:hover {
    color: #818cf8 !important;
}
.nst-nav-link::after {
    content: '';
    position: absolute;
    width: 0;
    height: 2px;
    bottom: 0;
    left: 0;
    background-color: #818cf8;
    transition: width 0.3s;
}
.nst-nav-link:hover::after {
    width: 100%;
}
.nst-signin-btn {
    color: #f8fafc !important;
    border: 1px solid #f8fafc;
    border-radius: 50rem;
    padding: 0.3rem 1.35rem;
    font-size: 0.875rem;
    margin-left: 1rem;
    text-decoration: none !important;
    transition: all 0.25s ease;
}
.nst-signin-btn:hover {
    background: #f8fafc;
    color: #0f172a !important;
}

/* Header Section */
.header-section {
    padding: 6.5rem 0 3rem;
    text-align: center;
    position: relative;
    z-index: 2;
}
.header-section h1 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    font-size: 3.5rem !important;
    background: linear-gradient(to right, #818cf8, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0 0 30px rgba(192, 132, 252, 0.3);
    margin-bottom: 1rem !important;
    line-height: 1.15 !important;
}
.header-section .lead {
    font-size: 1.25rem;
    color: #94a3b8;
    border-right: 2px solid rgba(255, 255, 255, 0.75);
    white-space: nowrap;
    overflow: hidden;
    width: fit-content;
    max-width: 0;
    animation: typing 3.5s steps(40, end) forwards, blink-caret .75s step-end infinite;
    margin: 0 auto;
    display: inline-block;
    text-align: center;
}
@keyframes typing {
    from { max-width: 0 }
    to { max-width: 100% }
}
@keyframes blink-caret {
    from, to { border-color: transparent }
    50% { border-color: rgba(255, 255, 255, 0.75); }
}

/* Fade-in Animation */
.fade-in-up {
    animation: fadeInUp 0.8s ease-out forwards;
    opacity: 0;
    transform: translateY(30px);
}
@keyframes fadeInUp {
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Glassmorphic Streamlit Card Containers */
.st-key-content_card,
.st-key-style_card {
    background: rgba(30, 41, 59, 0.6) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 20px !important;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5) !important;
    transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease !important;
    padding: 0 !important;
    overflow: hidden !important;
    gap: 0 !important;
}
.st-key-content_card:hover,
.st-key-style_card:hover {
    box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04) !important;
    border-color: rgba(129, 140, 248, 0.3) !important;
}
.st-key-content_card > div,
.st-key-style_card > div {
    padding: 0 !important;
    gap: 0 !important;
}
.nst-card-header {
    background: rgba(255, 255, 255, 0.05);
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    color: #f8fafc;
    font-family: 'Orbitron', sans-serif;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-size: 0.9rem;
    text-align: center;
    padding: 1rem;
    margin: 0;
}
.nst-card-body-pad {
    padding: 1.25rem 1.25rem 0.75rem 1.25rem;
}
.preview-image {
    width: 100%;
    height: 300px;
    object-fit: contain;
    background-color: #0f172a;
    border: 2px dashed #334155;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #64748b;
    font-size: 1.2rem;
    overflow: hidden;
}
.preview-image img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}

/* File uploader styling inside cards */
.st-key-content_card [data-testid="stFileUploader"],
.st-key-style_card [data-testid="stFileUploader"] {
    padding: 0 1.25rem 1.25rem 1.25rem !important;
}
[data-testid="stFileUploader"] label {
    display: none !important;
}
[data-testid="stFileUploaderDropzone"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #f8fafc !important;
    border-radius: 8px !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #818cf8 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #94a3b8 !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background-color: #334155 !important;
    color: #f8fafc !important;
    border: none !important;
    border-radius: 0.25rem !important;
    transition: background-color 0.2s !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background-color: #475569 !important;
}
[data-testid="stFileUploaderFile"] {
    background: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"] small {
    color: #e2e8f0 !important;
}

/* Style Strength Slider */
.nst-slider-label {
    font-family: 'Orbitron', sans-serif;
    letter-spacing: 1px;
    color: #a855f7;
    font-weight: 700;
    text-align: center;
    margin-top: 2.25rem;
    margin-bottom: 0.75rem;
    font-size: 1rem;
    text-transform: uppercase;
}
[data-testid="stSlider"] label {
    display: none !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child {
    height: 12px !important;
    border-radius: 15px !important;
    background: rgba(30, 41, 59, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.5) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background: linear-gradient(to right, #818cf8 0%, #c084fc 100%) !important;
    border-radius: 15px !important;
}
[data-testid="stSlider"] [role="slider"] {
    height: 24px !important;
    width: 24px !important;
    border-radius: 50% !important;
    background: #fff !important;
    box-shadow: 0 0 10px #c084fc, 0 0 20px #818cf8 !important;
    border: 3px solid #1e293b !important;
}
[data-testid="stSliderThumbValue"] {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
    color: #fff !important;
    padding: 3px 10px !important;
    border-radius: 15px !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.85rem !important;
    box-shadow: 0 5px 15px rgba(168, 85, 247, 0.4) !important;
}
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {
    color: #94a3b8 !important;
    font-size: 0.8rem !important;
}

/* Primary Transfer Style Button */
.st-key-transfer_style_btn,
[data-testid="stElementContainer"]:has(.stButton) {
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
    margin-left: auto !important;
    margin-right: auto !important;
}
[data-testid="stButton"],
.stButton {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
    margin-top: 2rem !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
    border: none !important;
    color: #ffffff !important;
    padding: 15px 50px !important;
    font-size: 1.2rem !important;
    font-family: 'Orbitron', sans-serif !important;
    border-radius: 50px !important;
    transition: all 0.3s !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    box-shadow: 0 10px 20px -10px rgba(168, 85, 247, 0.5) !important;
    animation: glowing 2s infinite !important;
    width: auto !important;
    min-height: 60px !important;
    margin: 0 auto !important;
}
.stButton > button p {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 1.2rem !important;
    letter-spacing: 2px !important;
    margin: 0 !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%) !important;
    box-shadow: 0 20px 30px -10px rgba(168, 85, 247, 0.6) !important;
    color: #ffffff !important;
}
@keyframes glowing {
    0% { box-shadow: 0 0 5px #a855f7; }
    50% { box-shadow: 0 0 20px #a855f7, 0 0 10px #6366f1; }
    100% { box-shadow: 0 0 5px #a855f7; }
}

/* Result Card */
.st-key-result_card {
    background: rgba(30, 41, 59, 0.6) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid #198754 !important;
    border-radius: 20px !important;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5) !important;
    padding: 0 !important;
    overflow: hidden !important;
    margin-top: 2.5rem !important;
    gap: 0 !important;
}
.st-key-result_card > div {
    padding: 0 !important;
    gap: 0 !important;
}
.nst-result-header {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: #ffffff;
    font-weight: 700;
    font-family: 'Orbitron', sans-serif;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-size: 0.9rem;
    text-align: center;
    padding: 1rem;
    margin: 0;
}
.nst-result-img {
    width: 100%;
    display: block;
    border-radius: 0 0 20px 20px;
}

/* Download Button */
.st-key-download_result_btn,
[data-testid="stElementContainer"]:has(.stDownloadButton) {
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
    margin-left: auto !important;
    margin-right: auto !important;
}
.stDownloadButton {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
    padding: 1rem 0 1.4rem 0 !important;
}
.stDownloadButton > button {
    background: transparent !important;
    border: 1px solid #f8fafc !important;
    color: #f8fafc !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.25rem !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.25s ease !important;
}
.stDownloadButton > button:hover {
    background: #f8fafc !important;
    color: #0f172a !important;
}

/* Alert Error */
.nst-alert-danger {
    background: rgba(220, 38, 38, 0.2);
    border: 1px solid #dc2626;
    color: #fecaca;
    padding: 1rem 1.25rem;
    border-radius: 0.375rem;
    margin-top: 1.5rem;
    text-align: center;
}

/* Loader Overlay */
.loader-overlay {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(15, 23, 42, 0.9);
    backdrop-filter: blur(5px);
    z-index: 9999;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
}
.cyber-spinner {
    width: 80px;
    height: 80px;
    border: 4px solid transparent;
    border-top: 4px solid #818cf8;
    border-right: 4px solid #c084fc;
    border-radius: 50%;
    animation: spin 1s linear infinite;
    box-shadow: 0 0 15px rgba(129, 140, 248, 0.5);
    margin-bottom: 1.5rem;
}
@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

/* FAQs Section */
.nst-faq-section {
    margin-top: 4rem;
    position: relative;
    z-index: 2;
}
.nst-faq-card {
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 20px;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
    overflow: hidden;
}
.nst-faq-body {
    padding: 1.25rem;
}
.nst-faq-item {
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.1);
    margin-bottom: 0.75rem;
    border-radius: 12px;
    overflow: hidden;
}
.nst-faq-item summary {
    background: rgba(15, 23, 42, 0.75);
    color: #e2e8f0;
    font-weight: 600;
    padding: 1rem 1.25rem;
    cursor: pointer;
    list-style: none;
    display: flex;
    justify-content: space-between;
    align-items: center;
    transition: background 0.25s ease, color 0.25s ease;
}
.nst-faq-item summary::-webkit-details-marker {
    display: none;
}
.nst-faq-item summary::after {
    content: "\\f078";
    font-family: "Font Awesome 6 Free";
    font-weight: 900;
    font-size: 0.8rem;
    color: #94a3b8;
    transition: transform 0.25s ease;
}
.nst-faq-item[open] summary {
    background: rgba(129, 140, 248, 0.2);
    color: #f8fafc;
}
.nst-faq-item[open] summary::after {
    transform: rotate(180deg);
    color: #f8fafc;
}
.nst-faq-item p {
    margin: 0;
    padding: 1rem 1.25rem;
    color: #94a3b8;
}

/* Footer Section (full-bleed) */
.footer-section {
    background: rgba(15, 23, 42, 0.95);
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    padding: 4rem 0 2rem;
    margin-top: 5rem;
    margin-left: calc(50% - 50vw);
    margin-right: calc(50% - 50vw);
    width: 100vw;
    color: #94a3b8;
    position: relative;
    z-index: 2;
}
.footer-inner {
    max-width: 1320px;
    margin: 0 auto;
    padding: 0 1.5rem;
}
.footer-grid {
    display: grid;
    grid-template-columns: 2fr 1fr 1.5fr 1.5fr;
    gap: 2rem;
}
@media (max-width: 991.98px) {
    .footer-grid {
        grid-template-columns: 1fr 1fr;
    }
}
@media (max-width: 575.98px) {
    .footer-grid {
        grid-template-columns: 1fr;
    }
    .header-section h1 {
        font-size: 2.3rem !important;
    }
}
.footer-section h5 {
    color: #f8fafc;
    font-family: 'Orbitron', sans-serif;
    margin-bottom: 1.5rem;
    font-size: 1.1rem;
}
.footer-link {
    color: #94a3b8 !important;
    text-decoration: none !important;
    transition: color 0.3s;
    display: block;
    margin-bottom: 0.8rem;
}
.footer-link:hover {
    color: #818cf8 !important;
}
.social-icon {
    width: 40px;
    height: 40px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(255, 255, 255, 0.05);
    border-radius: 50%;
    color: #f8fafc !important;
    margin-right: 10px;
    transition: all 0.3s;
    text-decoration: none !important;
}
.social-icon:hover {
    background: #818cf8;
    color: white !important;
}
.nst-muted {
    color: #6c757d;
    font-size: 0.875rem;
}
.nst-footer-hr {
    margin: 1.5rem 0;
    border: 0;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
}
.nst-copyright {
    text-align: center;
    color: #94a3b8;
    font-size: 0.875rem;
}
</style>
"""

BACKGROUND_AND_NAVBAR = """
<div class="scanlines"></div>
<div class="orb orb-1"></div>
<div class="orb orb-2"></div>
<div class="orb orb-3"></div>
<nav class="nst-navbar">
<div class="nst-navbar-inner">
<a class="nst-navbar-brand" href="#"><i class="fas fa-brain"></i>NeuralArt</a>
<div class="nst-nav-right">
<a class="nst-nav-link" href="#">Home</a>
<a class="nst-nav-link" href="#">Gallery</a>
<a class="nst-nav-link" href="#">Features</a>
<a class="nst-nav-link" href="#">Pricing</a>
<a class="nst-nav-link" href="#">Contact</a>
<a href="#" class="nst-signin-btn">Sign In</a>
</div>
</div>
</nav>
<div class="header-section">
<h1>STYLEFORGE AI</h1>
<p class="lead">Redefine Reality with AI-Powered Artistry</p>
</div>
"""

NEURAL_CANVAS_SCRIPT = """
<script>
(function() {
    try {
        const doc = window.parent.document;
        const win = window.parent;
        if (doc.getElementById('neuralCanvas')) return;

        const canvas = doc.createElement('canvas');
        canvas.id = 'neuralCanvas';
        canvas.style.position = 'fixed';
        canvas.style.top = '0';
        canvas.style.left = '0';
        canvas.style.width = '100%';
        canvas.style.height = '100%';
        canvas.style.zIndex = '0';
        canvas.style.pointerEvents = 'none';
        doc.body.prepend(canvas);

        const ctx = canvas.getContext('2d');
        let width, height;
        let particles = [];
        let mouse = { x: null, y: null, radius: 150 };

        function resize() {
            width = canvas.width = win.innerWidth;
            height = canvas.height = win.innerHeight;
        }

        class Particle {
            constructor() {
                this.x = Math.random() * width;
                this.y = Math.random() * height;
                this.vx = (Math.random() - 0.5) * 0.5;
                this.vy = (Math.random() - 0.5) * 0.5;
                this.size = Math.random() * 3 + 1.5;
                this.hue = Math.floor(Math.random() * 10) * 36;
                this.density = (Math.random() * 30) + 1;
            }
            update() {
                this.x += this.vx;
                this.y += this.vy;

                if (mouse.x != null) {
                    let dx = mouse.x - this.x;
                    let dy = mouse.y - this.y;
                    let distance = Math.sqrt(dx * dx + dy * dy);
                    if (distance < mouse.radius && distance > 0) {
                        const forceDirectionX = dx / distance;
                        const forceDirectionY = dy / distance;
                        const force = (mouse.radius - distance) / mouse.radius;
                        const directionX = forceDirectionX * force * this.density;
                        const directionY = forceDirectionY * force * this.density;
                        this.x -= directionX;
                        this.y -= directionY;
                    }
                }

                if (this.x < 0 || this.x > width) this.vx *= -1;
                if (this.y < 0 || this.y > height) this.vy *= -1;
                this.hue = (this.hue + 0.2) % 360;
            }
            draw() {
                ctx.fillStyle = `hsla(${this.hue}, 70%, 60%, 0.3)`;
                ctx.beginPath();
                ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        function initParticles() {
            particles = [];
            const numParticles = Math.floor(win.innerWidth / 15);
            for (let i = 0; i < numParticles; i++) particles.push(new Particle());
        }

        function animate() {
            ctx.clearRect(0, 0, width, height);
            particles.forEach((p, i) => {
                p.update();
                p.draw();
                for (let j = i + 1; j < particles.length; j++) {
                    const p2 = particles[j];
                    const d = Math.hypot(p.x - p2.x, p.y - p2.y);
                    if (d < 100) {
                        ctx.strokeStyle = `hsla(${p.hue}, 70%, 60%, ${0.15 * (1 - d/100)})`;
                        ctx.lineWidth = 1;
                        ctx.beginPath();
                        ctx.moveTo(p.x, p.y);
                        ctx.lineTo(p2.x, p2.y);
                        ctx.stroke();
                    }
                }
            });
            win.requestAnimationFrame(animate);
        }

        win.addEventListener('resize', () => { resize(); initParticles(); });
        win.addEventListener('mousemove', (event) => {
            mouse.x = event.clientX;
            mouse.y = event.clientY;
        });
        resize();
        initParticles();
        animate();
    } catch (e) {
        // Ignore if iframe sandbox blocks parent access
    }
})();
</script>
"""

FAQS_AND_FOOTER = """
<section class="nst-faq-section fade-in-up">
<div class="nst-faq-card">
<div class="nst-card-header">FAQs</div>
<div class="nst-faq-body">
<details class="nst-faq-item">
<summary>1. Is it a pretrained model?</summary>
<p>No, we train a model ourselves.</p>
</details>
<details class="nst-faq-item">
<summary>2. Is it a free platform?</summary>
<p>This demo is currently available as a free experience.</p>
</details>
<details class="nst-faq-item">
<summary>3. Which styles of painting can be used?</summary>
<p>You can use almost any painting style image (impressionist, abstract, cubist, watercolor, sketch, and more) as the style reference.</p>
</details>
<details class="nst-faq-item">
<summary>4. Tech stack of the project?</summary>
<p>Python, PyTorch, Flask.</p>
</details>
<details class="nst-faq-item">
<summary>5. Which dataset / how big data?</summary>
<p>The model is trained on large-scale image datasets.</p>
</details>
</div>
</div>
</section>
<footer class="footer-section">
<div class="footer-inner">
<div class="footer-grid">
<div>
<h5><i class="fas fa-brain me-2"></i>NeuralArt</h5>
<p style="margin-bottom: 1.5rem;">"Every artist dips his brush in his own soul, and paints his own nature into his pictures."</p>
<p class="nst-muted">Empowering creators with state-of-the-art AI tools to reimagine reality through the lens of artistic expression.</p>
</div>
<div>
<h5>Quick Links</h5>
<a href="#" class="footer-link">Home</a>
<a href="#" class="footer-link">About Us</a>
<a href="#" class="footer-link">Showcase</a>
<a href="#" class="footer-link">API Docs</a>
</div>
<div>
<h5>Contact Us</h5>
<p style="margin-bottom: 0.5rem;"><i class="fas fa-map-marker-alt me-2"></i> 123 Innovation Dr, Tech City</p>
<p style="margin-bottom: 0.5rem;"><i class="fas fa-envelope me-2"></i> hello@neuralart.ai</p>
<p style="margin-bottom: 0.5rem;"><i class="fas fa-phone me-2"></i> +1 (555) 123-4567</p>
</div>
<div>
<h5>Follow Us</h5>
<div style="display: flex; margin-bottom: 1rem;">
<a href="#" class="social-icon"><i class="fab fa-twitter"></i></a>
<a href="#" class="social-icon"><i class="fab fa-facebook-f"></i></a>
<a href="#" class="social-icon"><i class="fab fa-instagram"></i></a>
<a href="#" class="social-icon"><i class="fab fa-github"></i></a>
</div>
<p class="nst-muted">Subscribe to our newsletter for the latest updates.</p>
</div>
</div>
<hr class="nst-footer-hr">
<div class="nst-copyright">&copy; 2025 NeuralArt Inc. All rights reserved. | Privacy Policy | Terms of Service</div>
</div>
</footer>
"""


# ---------------------------------------------------------------------------
# App UI
# ---------------------------------------------------------------------------
CSS_COMPACT = "\n".join(line.strip() for line in CSS.splitlines() if line.strip())
st.markdown(CSS_COMPACT, unsafe_allow_html=True)
st.markdown(BACKGROUND_AND_NAVBAR, unsafe_allow_html=True)
components.html(NEURAL_CANVAS_SCRIPT, height=0)

# Persist previous selections & result across reruns (mirrors hidden form fields in app.py)
if 'content_filename' not in st.session_state:
    st.session_state.content_filename = None
if 'content_bytes' not in st.session_state:
    st.session_state.content_bytes = None
if 'style_filename' not in st.session_state:
    st.session_state.style_filename = None
if 'style_bytes' not in st.session_state:
    st.session_state.style_bytes = None
if 'result_image_bytes' not in st.session_state:
    st.session_state.result_image_bytes = None
if 'result_filename' not in st.session_state:
    st.session_state.result_filename = None
if 'result_mime' not in st.session_state:
    st.session_state.result_mime = 'image/png'
if 'error' not in st.session_state:
    st.session_state.error = None

col_content, col_style = st.columns(2, gap='large')

with col_content:
    with st.container(border=True, key='content_card'):
        st.markdown('<div class="nst-card-header">Content Source</div>', unsafe_allow_html=True)
        content_preview_slot = st.empty()
        content_upload = st.file_uploader(
            'Content Image',
            type=list(ALLOWED_EXTENSIONS),
            key='content_uploader',
            label_visibility='collapsed',
        )
        if content_upload is not None and allowed_file(content_upload.name):
            st.session_state.content_filename = secure_filename_compat(content_upload.name)
            st.session_state.content_bytes = content_upload.getvalue()

        if st.session_state.content_bytes and st.session_state.content_filename:
            content_uri = bytes_to_data_uri(
                st.session_state.content_bytes,
                st.session_state.content_filename,
            )
            content_preview_html = (
                f'<div class="nst-card-body-pad">'
                f'<div class="preview-image"><img src="{content_uri}" alt="Content Image"></div>'
                f'</div>'
            )
        else:
            content_preview_html = (
                '<div class="nst-card-body-pad">'
                '<div class="preview-image"><span>Select Content Image</span></div>'
                '</div>'
            )
        content_preview_slot.markdown(content_preview_html, unsafe_allow_html=True)

with col_style:
    with st.container(border=True, key='style_card'):
        st.markdown('<div class="nst-card-header">Style Reference</div>', unsafe_allow_html=True)
        style_preview_slot = st.empty()
        style_upload = st.file_uploader(
            'Style Image',
            type=list(ALLOWED_EXTENSIONS),
            key='style_uploader',
            label_visibility='collapsed',
        )
        if style_upload is not None and allowed_file(style_upload.name):
            st.session_state.style_filename = secure_filename_compat(style_upload.name)
            st.session_state.style_bytes = style_upload.getvalue()

        if st.session_state.style_bytes and st.session_state.style_filename:
            style_uri = bytes_to_data_uri(
                st.session_state.style_bytes,
                st.session_state.style_filename,
            )
            style_preview_html = (
                f'<div class="nst-card-body-pad">'
                f'<div class="preview-image"><img src="{style_uri}" alt="Style Image"></div>'
                f'</div>'
            )
        else:
            style_preview_html = (
                '<div class="nst-card-body-pad">'
                '<div class="preview-image"><span>Select Style Image</span></div>'
                '</div>'
            )
        style_preview_slot.markdown(style_preview_html, unsafe_allow_html=True)

# Controls Section
_, ctrl_col, _ = st.columns([1, 4, 1])
with ctrl_col:
    st.markdown('<div class="nst-slider-label">STYLE STRENGTH</div>', unsafe_allow_html=True)
    alpha = st.slider(
        'Alpha',
        min_value=0.0,
        max_value=1.0,
        value=1.0,
        step=0.1,
        label_visibility='collapsed',
    )
    transfer_clicked = st.button('Transfer Style', key='transfer_style_btn')

loader_slot = st.empty()

if transfer_clicked:
    st.session_state.error = None
    content_filename = st.session_state.content_filename
    style_filename = st.session_state.style_filename

    if not content_filename:
        st.session_state.error = 'Please upload content image'
    elif not style_filename:
        st.session_state.error = 'Please upload style image'
    else:
        loader_slot.markdown(
            '<div class="loader-overlay">'
            '<div class="cyber-spinner"></div>'
            '<h3 style="color:#ffffff;font-family:\'Orbitron\',sans-serif;letter-spacing:2px;margin:0 0 0.5rem 0;">PROCESSING</h3>'
            '<p style="color:#94a3b8;margin:0;">Neural Network is dreaming...</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        try:
            encoder, decoder, device = load_models()

            content_image = Image.open(io.BytesIO(st.session_state.content_bytes)).convert('RGB')
            style_image = Image.open(io.BytesIO(st.session_state.style_bytes)).convert('RGB')

            alpha_val = float(alpha)
            stylized_image = style_transfer(content_image, style_image, encoder, decoder, alpha_val, device)

            result_filename = 'stylized_' + content_filename
            result_path = os.path.join(UPLOAD_FOLDER, result_filename)
            save_image(stylized_image, result_path)

            result_pil = tensor_to_pil(stylized_image)
            result_bytes, result_mime = pil_to_bytes(result_pil, result_filename)

            st.session_state.result_image_bytes = result_bytes
            st.session_state.result_filename = result_filename
            st.session_state.result_mime = result_mime
        except Exception as e:
            st.session_state.error = str(e)
        finally:
            loader_slot.empty()

# Stylized Result Section
if st.session_state.result_image_bytes and st.session_state.result_filename:
    _, res_col, _ = st.columns([1, 4, 1])
    with res_col:
        with st.container(border=True, key='result_card'):
            st.markdown('<div class="nst-result-header">Stylized Result</div>', unsafe_allow_html=True)
            result_uri = bytes_to_data_uri(
                st.session_state.result_image_bytes,
                st.session_state.result_filename,
            )
            st.markdown(
                f'<img src="{result_uri}" class="nst-result-img" alt="Stylized Image">',
                unsafe_allow_html=True,
            )
            st.download_button(
                label='Download Result',
                data=st.session_state.result_image_bytes,
                file_name=st.session_state.result_filename,
                mime=st.session_state.result_mime,
                key='download_result_btn',
            )

# Error Alert
if st.session_state.error:
    safe_error = html.escape(st.session_state.error)
    st.markdown(
        f'<div class="nst-alert-danger" role="alert"><strong>Error:</strong> {safe_error}</div>',
        unsafe_allow_html=True,
    )

# FAQs & Footer
st.markdown(FAQS_AND_FOOTER, unsafe_allow_html=True)
