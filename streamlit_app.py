import io
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

IMG_SIZE = 224
# Urutan harus sama dengan saat training: 0 = tidak_segar, 1 = segar
CLASSES = ["tidak_segar", "segar"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODEL_PATH = "models/best_fish_mobilenetv2.pth"

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def siapkan_foto(data):
    """Potong area transparan, lalu ganti latarnya dengan putih."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
    # abaikan piksel samar (watermark) saat mencari batas ikan
    kotak = img.getchannel("A").point(lambda a: 255 if a > 50 else 0).getbbox()
    if kotak:
        img = img.crop(kotak)
    putih = Image.new("RGBA", img.size, (255, 255, 255, 255))
    putih.alpha_composite(img)
    return putih.convert("RGB")


st.set_page_config(page_title="Deteksi Kesegaran Ikan", layout="centered")
st.title("Deteksi Kesegaran Ikan")
st.write("Unggah foto ikan untuk mendeteksi kondisi ikannya (**segar** atau **tidak_segar**).")


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, len(CLASSES)),
    )
    try:
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(MODEL_PATH, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model, device


try:
    model, device = load_model()
except Exception as e:
    st.error(f"Gagal memuat model ({MODEL_PATH}): {e}")
    st.stop()

uploaded_file = st.file_uploader("Pilih gambar ikan", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    img_rgb = siapkan_foto(uploaded_file.getvalue())

    st.image(img_rgb, caption="Gambar yang dibaca model", use_container_width=True)

    tensor = eval_transform(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100, 2)

    st.subheader(f"Hasil Deteksi: {pred_label.upper()}")
    st.write(f"Tingkat Keyakinan: **{confidence}%**")

    st.write("Probabilitas per kelas:")
    for i, nama in enumerate(CLASSES):
        p = min(max(float(probs[i]), 0.0), 1.0)
        st.progress(p, text=f"{nama}: {round(p * 100, 2)}%")
