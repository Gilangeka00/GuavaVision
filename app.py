from __future__ import annotations

import base64
import io
import time
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import efficientnet_b0

APP_TITLE = "GuavaVision"
MODEL_PATH = Path(__file__).parent / "model" / "guava_effnetb0_inference.pth"
LOW_CONFIDENCE_THRESHOLD = 60.0
TOP_K = 3
SCAN_SECONDS = 1.5  # jeda agar animasi pemindaian terlihat; isi 0 untuk mematikan
# Keterangan enam kelas penyakit tanpa ikon.
# Nama kelas harus disesuaikan dengan class_to_idx pada checkpoint model.
CLASS_INFO = {
    "Algal Spot": "Bercak alga",
    "Anthracnose": "Antraknosa",
    "Citrus Canker": "Kanker jeruk",
    "Healthy": "Daun sehat",
    "Red Rust": "Karat merah",
    "Spiraling Whitefly": "Kutu kebul spiral",
}

# Alias untuk mengakomodasi nama kelas yang mungkin berbeda di dataset/checkpoint.
CLASS_ALIASES = {
    "spiraling": "Spiraling Whitefly",
    "spiraling whitefly": "Spiraling Whitefly",
}

st.set_page_config(
    page_title=f"{APP_TITLE} | Deteksi Penyakit Daun Jambu",
    page_icon="🌿",
    layout="wide",
)


def html(content: str, target: Any = st) -> None:
    target.markdown(content, unsafe_allow_html=True)


html(
    """
<style>
[data-testid="stHeader"], footer {display:none;}
.stApp {font-family:"Segoe UI Variable","Segoe UI",system-ui,sans-serif;
  background-image:radial-gradient(circle at 0 0,rgba(46,160,90,.2),transparent 45%),radial-gradient(circle at 100% 100%,rgba(232,99,122,.16),transparent 45%);}
.block-container, [data-testid="stMainBlockContainer"] {max-width:1500px; padding:.8rem 1.5rem .4rem !important;}
[data-testid="stVerticalBlock"] {gap:.5rem;}
.hero {display:flex; align-items:center; justify-content:space-between; padding:.6rem 1.4rem; border-radius:14px; color:#fff;
  background:linear-gradient(110deg,#12432a,#2b8a55,#12432a); background-size:200% 100%; animation:flow 8s ease infinite;}
.title {font-size:1.7rem; font-weight:750;}
.leaf {display:inline-block; font-size:1.6rem; animation:float 3s ease-in-out infinite;}
.preview {position:relative; overflow:hidden; height:calc(100vh - 430px); min-height:160px; display:flex; align-items:center;
  justify-content:center; border-radius:12px; background:rgba(127,127,127,.12);}
.preview img {width:100%; height:100%; object-fit:contain;}
.scan::after {content:""; position:absolute; left:0; right:0; height:4px; background:#b5f25c;
  box-shadow:0 0 22px 8px rgba(181,242,92,.7); animation:scan 1.1s ease-in-out infinite alternate;}
.panel {height:calc(100vh - 245px); min-height:360px; display:flex; flex-direction:column; justify-content:center;
  gap:.45rem; text-align:center; animation:pop .45s ease;}
.empty {border:2px dashed rgba(127,127,127,.4); border-radius:12px; padding:1rem;}
.ring {width:clamp(110px,19vh,180px); aspect-ratio:1; margin:0 auto; border-radius:50%; display:grid; place-items:center;
  box-shadow:0 6px 24px rgba(0,0,0,.18);}
.ring span {width:78%; aspect-ratio:1; border-radius:50%; background:#fff; color:#12432a; display:grid; place-items:center;
  font-size:1.3rem; font-weight:750;}
.name {font-size:1.6rem; font-weight:750; line-height:1.2;}
.row {display:flex; justify-content:space-between; font-size:.9rem;}
.bar {height:8px; border-radius:6px; overflow:hidden; background:rgba(127,127,127,.22);}
.bar i {display:block; height:100%; background:linear-gradient(90deg,#2ea05a,#b5d66b); animation:grow 1.1s ease;}
.note {font-size:.85rem; padding:.4rem; border-radius:8px; background:rgba(46,160,90,.14);}
.warn {background:rgba(240,170,30,.25);}
.loader {width:60px; height:60px; margin:0 auto; border-radius:50%; border:6px solid rgba(46,160,90,.2);
  border-top-color:#2ea05a; animation:spin .8s linear infinite;}
.chips {display:grid; grid-template-columns:repeat(6,1fr); gap:.5rem;}
.chip {padding:.3rem .6rem; border-radius:10px; border:1px solid rgba(46,160,90,.4); background:rgba(46,160,90,.08);
  font-size:.85rem; line-height:1.3; transition:transform .2s;}
.chip:hover {transform:translateY(-3px);}
.chip small {display:block; opacity:.75;}
.chip.on {border:2px solid #e8637a; background:rgba(232,99,122,.22); animation:pulse 1.4s ease-in-out infinite;}
[data-testid="stFileUploaderDropzone"] {min-height:0; padding:.5rem .8rem; border:2px dashed #2ea05a; border-radius:12px;}
.stButton > button[kind="primary"] {background:linear-gradient(90deg,#1b6b40,#2b8a55); border:0; color:#fff; transition:transform .15s;}
.stButton > button[kind="primary"]:hover {transform:translateY(-2px);}
.stButton > button:disabled {opacity:.45;}
@keyframes flow {50% {background-position:100% 0;}}
@keyframes float {50% {transform:translateY(5px) rotate(18deg);}}
@keyframes pop {from {opacity:0; transform:scale(.92);}}
@keyframes grow {from {width:0;}}
@keyframes scan {from {top:0;} to {top:calc(100% - 4px);}}
@keyframes spin {to {transform:rotate(360deg);}}
@keyframes pulse {50% {box-shadow:0 0 14px rgba(232,99,122,.7);}}
@media (max-width:900px) {.preview,.panel {height:auto; min-height:220px;} .preview img {height:auto; max-height:320px;}
  .chips {grid-template-columns:repeat(2,1fr);}}
@media (prefers-reduced-motion:reduce) {.hero,.leaf,.panel,.scan::after,.bar i,.chip.on {animation:none;}}
</style>
"""
)


@st.cache_resource(show_spinner="Memuat model EfficientNet-B0...")
def load_model(model_path: str) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # weights_only=True agar tidak memuat objek Python arbitrer dari pickle.
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Versi PyTorch terlalu lama. Gunakan versi yang tercantum di requirements.txt."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "File model tidak dapat dibaca. Pastikan file .pth berasal dari notebook "
            "GuavaVision dan proses upload ke GitHub selesai dengan benar."
        ) from exc

    required_keys = {"model_state_dict", "architecture", "class_to_idx", "img_size", "normalization"}
    if not isinstance(checkpoint, dict) or not required_keys.issubset(checkpoint):
        raise ValueError(
            "Struktur checkpoint tidak sesuai. Gunakan guava_effnetb0_inference.pth "
            "yang dihasilkan pada Tahap 8 notebook."
        )
    if checkpoint["architecture"] != "efficientnet_b0":
        raise ValueError(f"Arsitektur model tidak didukung: {checkpoint['architecture']}")

    class_names = [
        name for name, _ in sorted(checkpoint["class_to_idx"].items(), key=lambda item: item[1])
    ]
    if len(class_names) != 6:
        raise ValueError(f"Checkpoint seharusnya memiliki 6 kelas, tetapi ditemukan {len(class_names)}.")

    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    image_size = int(checkpoint["img_size"])
    normalization = checkpoint["normalization"]
    image_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalization["mean"], std=normalization["std"]),
        ]
    )
    return {
        "model": model,
        "transform": image_transform,
        "class_names": class_names,
        "device": device,
        "image_size": image_size,
    }


def predict_image(image: Image.Image, bundle: dict[str, Any]) -> list[tuple[str, float]]:
    """Prediksi satu gambar dan kembalikan Top-3 kelas beserta persentasenya."""
    tensor = bundle["transform"](image).unsqueeze(0).to(bundle["device"])
    with torch.inference_mode():
        probabilities = torch.softmax(bundle["model"](tensor), dim=1)[0]

    values, indices = torch.topk(probabilities, k=min(TOP_K, len(bundle["class_names"])))
    return [
        (bundle["class_names"][int(index)], float(value) * 100.0)
        for value, index in zip(values.cpu().tolist(), indices.cpu().tolist())
    ]


def read_uploaded_image(file_bytes: bytes) -> Image.Image:
    """Baca gambar, koreksi orientasi EXIF, dan ubah menjadi RGB."""
    with Image.open(io.BytesIO(file_bytes)) as source_image:
        return ImageOps.exif_transpose(source_image).convert("RGB")


def preview_html(image: Image.Image, scanning: bool = False) -> str:
    thumbnail = image.copy()
    thumbnail.thumbnail((900, 900))
    buffer = io.BytesIO()
    thumbnail.save(buffer, format="JPEG", quality=85)
    data = base64.b64encode(buffer.getvalue()).decode()
    css_class = "preview scan" if scanning else "preview"
    return f'<div class="{css_class}"><img src="data:image/jpeg;base64,{data}" alt="Foto daun"></div>'


html(
    '<div class="hero"><div class="title">🌿 GuavaVision</div>'
    '<div>Deteksi penyakit daun jambu biji dengan <b>EfficientNet-B0</b> <span class="leaf">🍃</span></div></div>'
)

if not MODEL_PATH.is_file():
    st.error("File model belum ditemukan. Letakkan di model/guava_effnetb0_inference.pth")
    st.stop()

try:
    model_bundle = load_model(str(MODEL_PATH))
except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()

left_col, right_col = st.columns(2, gap="medium")
image = None
detected = ""

with left_col, st.container(border=True):
    uploaded_file = st.file_uploader(
        "Unggah foto daun jambu biji",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
    )
    preview_slot = st.empty()
    if uploaded_file is not None:
        try:
            image = read_uploaded_image(uploaded_file.getvalue())
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("File tidak dapat dibaca sebagai gambar. Coba JPG atau PNG.")
    html(
        preview_html(image) if image is not None else '<div class="preview">🍃 Pratinjau foto</div>',
        preview_slot,
    )
    predict_clicked = st.button(
        "🔍 Deteksi Penyakit",
        type="primary",
        use_container_width=True,
        disabled=image is None,
    )

with right_col, st.container(border=True):
    html("<b>Hasil klasifikasi</b>")
    result_slot = st.empty()

    if predict_clicked and image is not None:
        try:
            html(preview_html(image, scanning=True), preview_slot)
            html('<div class="panel"><div class="loader"></div>Memindai daun...</div>', result_slot)
            time.sleep(SCAN_SECONDS)
            predictions = predict_image(image, model_bundle)
            detected, confidence = predictions[0]
            key = detected.lower().replace("_", " ")
            color = "#2ea05a" if key == "healthy" else "#e8637a"
            canonical_key = CLASS_ALIASES.get(key, detected)
            local = CLASS_INFO.get(canonical_key, "")
            bars = "".join(
                f'<div class="row"><span>{escape(name)}</span><b>{score:.2f}%</b></div>'
                f'<div class="bar"><i style="width:{score:.2f}%"></i></div>'
                for name, score in predictions
            )
            if confidence < LOW_CONFIDENCE_THRESHOLD:
                note = '<div class="note warn">⚠️ Confidence rendah. Coba foto yang lebih fokus dan terang.</div>'
            else:
                note = '<div class="note">Skor model bukan jaminan benar dan bukan pengganti ahli tanaman.</div>'
            html(
                '<div class="panel">'
                f'<div class="ring" style="background:conic-gradient({color} {confidence:.1f}%,#ddd 0)">'
                f"<span>{confidence:.1f}%</span></div>"
                f'<div><div class="name">{escape(detected)}</div>{local}</div>'
                f"{bars}{note}</div>",
                result_slot,
            )
        except Exception as error:
            result_slot.error(f"Terjadi kesalahan saat prediksi: {error}")
        finally:
            html(preview_html(image), preview_slot)
    else:
        html(
            '<div class="panel empty"><div style="font-size:3rem">🔬</div><b>Belum ada hasil</b>'
            "<div>Unggah foto, lalu klik Deteksi Penyakit.</div>"
            "<small>Gunakan hanya daun jambu biji. Model selalu memilih salah satu dari 6 kelas.</small></div>",
            result_slot,
        )

active = detected.lower().replace("_", " ")
active = CLASS_ALIASES.get(active, active)
chips = "".join(
    f'<div class="chip{" on" if name.lower() == active.lower() else ""}">'
    f'<b>{escape(name)}</b><small>{escape(label)}</small></div>'
    for name, label in CLASS_INFO.items()
)
html(f'<div class="chips">{chips}</div>')