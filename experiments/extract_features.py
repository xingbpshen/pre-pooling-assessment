"""Embed every Waterbirds image with the frozen ResNet-50."""
import os, time
import numpy as np
from PIL import Image
from dataset.waterbirds import load_metadata
from models.encoder import ResNet50Encoder
from utils.device import pick_device
from utils.paths import WATERBIRDS_DIR, WATERBIRDS_FEATURES


def run(device="auto", batch_size=64):
    device = pick_device(device)
    meta = load_metadata()
    encoder = ResNet50Encoder(device)
    files = meta["img_filename"].tolist()
    print(f"{len(files)} images, device={device}")
    emb, t0 = [], time.time()
    for i in range(0, len(files), batch_size):
        images = [Image.open(os.path.join(WATERBIRDS_DIR, f)).convert("RGB")
                  for f in files[i:i + batch_size]]
        emb.append(encoder(images))
        if (i // batch_size) % 20 == 0:
            print(f"  {i + len(images)}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(WATERBIRDS_FEATURES), exist_ok=True)
    np.savez(WATERBIRDS_FEATURES, ids=meta["img_id"].to_numpy(),
             emb=np.concatenate(emb).astype(np.float32), device=device)
    print(f"saved {WATERBIRDS_FEATURES}")
