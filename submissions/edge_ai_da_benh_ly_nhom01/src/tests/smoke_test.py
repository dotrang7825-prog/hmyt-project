"""Kiểm tra nhanh (1–3 phút, không cần dữ liệu thật, không tải trọng số):
mọi tổ hợp backbone × fusion × clinical chạy được forward + backward; đóng băng backbone hoạt động.

  python tests/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from src.annotations import CLIN_DIM
from src.labels import NUM_CLASSES
from src.losses import BCE, AsymmetricLoss, TotalLoss
from src.models import BilateralNet, param_breakdown

B, S = 2, 224


def batch():
    return {"left": torch.randn(B, 3, S, S), "right": torch.randn(B, 3, S, S), "clin": torch.randn(B, CLIN_DIM),
            "y": torch.randint(0, 2, (B, NUM_CLASSES)).float(),
            "y_left": torch.randint(0, 2, (B, NUM_CLASSES)).float(),
            "y_right": torch.randint(0, 2, (B, NUM_CLASSES)).float(),
            "m_left": torch.tensor([1.0, 0.0]), "m_right": torch.tensor([1.0, 1.0])}


n = 0
for backbone in ["resnet18", "convnext_atto"]:
    for fusion in ["sum", "prod", "concat", "dcnet", "xattn"]:
        for clinical in ["none", "concat", "film"]:
            for crit in (BCE(), AsymmetricLoss()):
                m = BilateralNet(backbone, pretrained=False, fusion=fusion, clinical=clinical, img_size=S,
                                 aux_eye=True, xattn_dim=64, xattn_layers=1)
                b = batch()
                out = m(b["left"], b["right"], b["clin"])
                loss, _ = TotalLoss(crit, 0.3)(out, b)
                loss.backward()          # mỗi lần một đồ thị mới -> không lỗi backward hai lần
                assert out["logits"].shape == (B, NUM_CLASSES) and torch.isfinite(loss)
                n += 1
            print(f"OK  {backbone:14s} {fusion:7s} {clinical:7s} loss={loss.item():.3f}")

m = BilateralNet("resnet18", pretrained=False, fusion="xattn", clinical="film", img_size=S, aux_eye=True,
                 xattn_dim=64, xattn_layers=1, freeze_backbone=True)
m.train(); assert not m.backbone.training, "backbone đóng băng phải ở chế độ eval"
pb = param_breakdown(m)
assert pb["TRAINABLE"] < pb["TOTAL"]
print("OK  freeze_backbone:", pb)
print(f"Tất cả {n} tổ hợp chạy được.")
