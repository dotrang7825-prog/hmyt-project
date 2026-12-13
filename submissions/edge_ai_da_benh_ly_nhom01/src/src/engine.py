"""Phần dùng chung cho train.py, clinical_importance.py, gradcam.py: chuẩn bị dữ liệu, DataLoader, suy luận."""
import contextlib
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .annotations import check_images, load_annotations, make_splits
from .dataset import ODIRPairDataset


def autocast(dev, amp):
    """Chỉ bật AMP (FP16) trên CUDA; MPS/CPU chạy FP32."""
    if amp and dev.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def prepare_df(cfg, verbose=True):
    """Đọc nhãn, loại ca không dùng được, gán fold. Mọi thí nghiệm dùng CHUNG cách chia (seed cố định)."""
    d = cfg["data"]
    df = check_images(load_annotations(d["annotations"]), d["image_dir"])
    if d.get("drop_bad_images", True):
        bad = (df.left_bad == 1) | (df.right_bad == 1)
        if verbose:
            print(f"Tổng {len(df)} bệnh nhân có đủ 2 ảnh; loại {int(bad.sum())} BN có ảnh không phải đáy mắt")
        df = df[~bad].reset_index(drop=True)
    if d.get("limit"):
        df = df.sample(n=min(len(df), d["limit"]), random_state=cfg["seed"]).reset_index(drop=True)
        return make_splits(df, d["n_folds"], seed=cfg["seed"])
    split_file = d.get("split_file", "runs/splits.csv")
    if os.path.exists(split_file):
        return df.merge(pd.read_csv(split_file)[["pid", "fold"]], on="pid", how="inner")
    df = make_splits(df, d["n_folds"], seed=cfg["seed"])
    os.makedirs(os.path.dirname(split_file) or ".", exist_ok=True)
    df[["pid", "fold"]].to_csv(split_file, index=False)
    return df


def make_loader(cfg, df, train, stats):
    d = cfg["data"]
    ds = ODIRPairDataset(df, d["image_dir"], d["img_size"], train, stats, d.get("mirror_right", True),
                         clin_dropout=d.get("clin_dropout", 0.0) if train else 0.0,
                         swap_prob=d.get("swap_prob", 0.0) if train else 0.0)
    return DataLoader(ds, cfg["train"]["batch_size"], shuffle=train, drop_last=train,
                      num_workers=d.get("num_workers", 4), pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, loader, dev, amp):
    """Trả về dict: p (bệnh nhân), y, pid, và pL/pR (từng mắt) nếu mô hình có đầu phụ."""
    model.eval()
    P, Y, PID, PL, PR = [], [], [], [], []
    for b in loader:
        b = to_dev(b, dev)
        with autocast(dev, amp):
            out = model(b["left"], b["right"], b["clin"])
        P.append(np.nan_to_num(torch.sigmoid(out["logits"].float()).cpu().numpy(), nan=0.5))
        Y.append(b["y"].cpu().numpy()); PID += b["pid"].cpu().tolist()
        if "logits_left" in out:
            PL.append(torch.sigmoid(out["logits_left"].float()).cpu().numpy())
            PR.append(torch.sigmoid(out["logits_right"].float()).cpu().numpy())
    r = {"p": np.concatenate(P), "y": np.concatenate(Y), "pid": np.array(PID)}
    if PL:
        r["pL"], r["pR"] = np.concatenate(PL), np.concatenate(PR)
    return r


def load_checkpoint(path, dev):
    from .models import build_model
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = build_model(ck["cfg"], pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["cfg"], ck["clin_stats"]
