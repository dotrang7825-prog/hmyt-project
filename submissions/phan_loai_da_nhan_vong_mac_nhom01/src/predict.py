"""Suy luận cho MỘT bệnh nhân (ảnh gốc chưa tiền xử lý).

  python predict.py --ckpt runs/e6_proposed_full/fold0_best.pt \
      --left "ODIR-5K/Training Images/0_left.jpg" --right "ODIR-5K/Training Images/0_right.jpg" --age 69 --sex female
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch

from src.annotations import clinical_vector
from src.dataset import build_transforms
from src.engine import load_checkpoint
from src.labels import CLASSES, CLASS_NAMES
from src.preprocess import apply_clahe, crop_black_border, pad_to_square
from src.utils import get_device


def load_img(path, mirror, tf, clahe=False):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(pad_to_square(crop_black_border(img)), (512, 512), interpolation=cv2.INTER_AREA)
    if clahe:
        img = apply_clahe(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if mirror:
        img = img[:, ::-1].copy()
    return tf(image=img)["image"][None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--left", required=True); ap.add_argument("--right", required=True)
    ap.add_argument("--age", type=float); ap.add_argument("--sex", choices=["male", "female"])
    ap.add_argument("--clahe", action="store_true", help="bật nếu cache huấn luyện dùng --clahe")
    a = ap.parse_args()
    dev = get_device()
    model, cfg, stats = load_checkpoint(a.ckpt, dev)
    tf = build_transforms(cfg["data"]["img_size"], train=False)
    xl = load_img(a.left, False, tf, a.clahe).to(dev)
    xr = load_img(a.right, cfg["data"].get("mirror_right", True), tf, a.clahe).to(dev)
    row = pd.Series({"age": np.nan if a.age is None else a.age, "sex": np.nan if a.sex is None else int(a.sex == "male")})
    clin = torch.from_numpy(clinical_vector(row, stats))[None].to(dev)
    with torch.no_grad():
        out = model(xl, xr, clin)
    p = torch.sigmoid(out["logits"])[0].cpu().numpy()
    eyes = "logits_left" in out
    if eyes:
        pl = torch.sigmoid(out["logits_left"])[0].cpu().numpy(); pr = torch.sigmoid(out["logits_right"])[0].cpu().numpy()
    print(f"{'Lớp':4s} {'Bệnh':22s} {'Bệnh nhân':>9s}" + (f" {'Mắt trái':>9s} {'Mắt phải':>9s}" if eyes else ""))
    for j, c in enumerate(CLASSES):
        line = f"{c:4s} {CLASS_NAMES[c]:22s} {p[j]:9.3f}" + (f" {pl[j]:9.3f} {pr[j]:9.3f}" if eyes else "")
        print(line + ("  <==" if p[j] > 0.5 else ""))
    print("\nLưu ý: công cụ hỗ trợ nghiên cứu, không thay thế chẩn đoán của bác sĩ.")


if __name__ == "__main__":
    main()
