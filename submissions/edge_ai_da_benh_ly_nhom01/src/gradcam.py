"""Grad-CAM cho mô hình hai mắt: vùng nào trên MỖI mắt làm tăng xác suất một bệnh.

Chế độ tự động (khuyên dùng, chạy NGAY SAU train.py trong cùng phiên để còn checkpoint):
  python gradcam.py --run runs/e6_proposed_full --auto
  -> với mỗi bệnh: 1 ca đúng tự tin nhất (TP), 1 ca bỏ sót nặng nhất (FN), 1 ca báo nhầm nặng nhất (FP);
     dùng đúng checkpoint của fold mà bệnh nhân đó nằm trong tập test.

Chế độ một ca:
  python gradcam.py --run runs/e6_proposed_full --pid 123 --cls D
"""
import argparse
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.annotations import clinical_vector
from src.dataset import build_transforms
from src.engine import load_checkpoint, prepare_df
from src.labels import CLASSES, CLASS_NAMES
from src.utils import get_device


def cam_for(model, cfg, stats, row, cls_idx, dev):
    size = cfg["data"]["img_size"]; tf = build_transforms(size, False)
    mirror = cfg["data"].get("mirror_right", True)
    raw, xs = [], []
    for f, m in ((row["left"], False), (row["right"], mirror)):
        img = cv2.cvtColor(cv2.imread(os.path.join(cfg["data"]["image_dir"], f)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size)); raw.append(img)
        xs.append(tf(image=img[:, ::-1].copy() if m else img)["image"][None].to(dev))
    clin = torch.from_numpy(clinical_vector(row, stats))[None].to(dev)
    model.zero_grad()
    out = model(xs[0], xs[1], clin)
    feats = model._feats; feats.retain_grad()
    prob = torch.sigmoid(out["logits"])[0].detach().cpu().numpy()
    out["logits"][0, cls_idx].backward()
    w = feats.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(1))
    cam = F.interpolate(cam[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0].detach().cpu().numpy()
    if mirror:
        cam[1] = cam[1][:, ::-1]
    cam = cam / (cam.max() + 1e-8)
    eye = None
    if "logits_left" in out:
        eye = (torch.sigmoid(out["logits_left"])[0, cls_idx].item(), torch.sigmoid(out["logits_right"])[0, cls_idx].item())
    return raw, cam, prob, eye


def draw(raw, cam, prob, eye, row, cls_idx, title, path):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for k, name in enumerate(["Mắt trái", "Mắt phải"]):
        ax[2 * k].imshow(raw[k]); ax[2 * k].set_title(f"{name} – ảnh gốc"); ax[2 * k].axis("off")
        ax[2 * k + 1].imshow(raw[k]); ax[2 * k + 1].imshow(cam[k], cmap="jet", alpha=0.4); ax[2 * k + 1].axis("off")
        t = f"{name} – Grad-CAM"
        if eye:
            t += f"\np(mắt) = {eye[k]:.2f}"
        ax[2 * k + 1].set_title(t)
    truth = "".join(c for c in CLASSES if row[c] == 1)
    c = CLASSES[cls_idx]
    fig.suptitle(f"{title} | BN {int(row['pid'])}, {'' if pd.isna(row['age']) else int(row['age'])} tuổi | "
                 f"nhãn thật: {truth} | {c} ({CLASS_NAMES[c]}): p = {prob[cls_idx]:.3f}\n"
                 f"KW trái: {row['left_kw']} | KW phải: {row['right_kw']}", fontsize=10)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--pid", type=int); ap.add_argument("--cls")
    a = ap.parse_args()
    dev = get_device()
    preds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.run, "fold*_test_pred.csv")))])
    models, df = {}, None

    def get(fold):
        if fold not in models:
            models[fold] = load_checkpoint(os.path.join(a.run, f"fold{fold}_best.pt"), dev)
        return models[fold]

    jobs = []
    if a.auto:
        for j, c in enumerate(CLASSES):
            pos, neg = preds[preds[f"y_{c}"] == 1], preds[preds[f"y_{c}"] == 0]
            if len(pos):
                jobs.append(("TP – đúng, tự tin nhất", pos.sort_values(f"p_{c}").iloc[-1], j))
                jobs.append(("FN – bỏ sót nặng nhất", pos.sort_values(f"p_{c}").iloc[0], j))
            if len(neg):
                jobs.append(("FP – báo nhầm nặng nhất", neg.sort_values(f"p_{c}").iloc[-1], j))
    else:
        jobs.append(("Ca chọn tay", preds[preds.pid == a.pid].iloc[0], CLASSES.index(a.cls)))

    for title, pr, j in jobs:
        model, cfg, stats = get(int(pr["fold"]))
        if df is None:
            df = prepare_df(cfg, verbose=False).set_index("pid", drop=False)
        row = df.loc[int(pr["pid"])]
        raw, cam, prob, eye = cam_for(model, cfg, stats, row, j, dev)
        tag = title.split(" ")[0]
        path = os.path.join(a.run, "analysis", "gradcam", f"{CLASSES[j]}_{tag}_pid{int(pr['pid'])}.png")
        draw(raw, cam, prob, eye, row, j, title, path)
        print("Đã lưu", path)


if __name__ == "__main__":
    main()
