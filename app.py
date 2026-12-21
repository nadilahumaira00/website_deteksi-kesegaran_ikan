from contextlib import asynccontextmanager
import io
import os

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

IMG_SIZE = 224
CLASSES = ["segar", "tidak_segar"]  # 0: segar, 1: tidak_segar
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODEL_PATH = os.path.join("models", "best_fish_mobilenetv2.pth")

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

state = {}


def load_fish_model(weights_path: str, device: torch.device) -> nn.Module:
  if not os.path.exists(weights_path):
    raise FileNotFoundError(f"File bobot tidak ditemukan: {weights_path}")

  model = models.mobilenet_v2(weights=None)
  model.classifier = nn.Sequential(
      nn.Dropout(0.2),
      nn.Linear(model.last_channel, len(CLASSES)),
  )

  try:
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
  except TypeError:
    ckpt = torch.load(weights_path, map_location=device)

  if isinstance(ckpt, dict) and "state_dict" in ckpt:
    ckpt = ckpt["state_dict"]

  model.load_state_dict(ckpt)
  model.to(device)
  model.eval()
  return model


@asynccontextmanager
async def lifespan(app: FastAPI):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  state["device"] = device
  state["model"] = load_fish_model(MODEL_PATH, device)
  yield
  state.clear()


app = FastAPI(title="Deteksi Kesegaran Ikan", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
  return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict")
async def predict_fish(file: UploadFile = File(...)):
  if not file.content_type or not file.content_type.startswith("image/"):
    raise HTTPException(status_code=400, detail="File harus berupa gambar.")

  raw_bytes = await file.read()
  try:
    with Image.open(io.BytesIO(raw_bytes)) as img:
      img_rgb = ImageOps.exif_transpose(img).convert("RGB")
  except Exception as exc:
    raise HTTPException(status_code=400, detail=f"Gambar tidak valid: {exc}")

  tensor = eval_transform(img_rgb).unsqueeze(0).to(state["device"])
  with torch.no_grad():
    logits = state["model"](tensor)
    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

  pred_idx = int(np.argmax(probs))
  return {
      "prediction": CLASSES[pred_idx],
      "confidence": round(float(probs[pred_idx]) * 100, 2),
      "probabilities": {
          CLASSES[0]: round(float(probs[0]) * 100, 2),
          CLASSES[1]: round(float(probs[1]) * 100, 2),
      },
  }