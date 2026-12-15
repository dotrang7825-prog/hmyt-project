"""Mô hình hai mắt (+ lâm sàng) cho phân loại đa nhãn ODIR, mức bệnh nhân.

Thành phần (mỗi thành phần bật/tắt được trong config để làm ablation):
  backbone : mạng xương sống CNN dùng chung cho hai mắt (timm)
  fusion   : "sum" | "prod"  – Li et al. 2021 [4] (baseline)
             "concat"        – ghép trái|phải (Wang et al. 2020 [6])
             "dcnet"         – tương quan dày đặc hai mắt (tái hiện He et al. 2021 [9], BÀI GỐC)
             "xattn"         – ĐỀ XUẤT: Transformer chú ý trong-mắt + giữa-hai-mắt, gộp đối xứng max/mean
  clinical : "none" | "concat" (ghép muộn kiểu HyMNet [15]) | "film" (ĐỀ XUẤT: tuổi/giới điều biến đặc trưng ảnh)
  aux_eye  : đầu phụ dự đoán bệnh TỪNG MẮT (nhãn lấy từ keywords) -> định vị mắt bệnh
"""
import contextlib
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .annotations import CLIN_DIM
from .labels import NUM_CLASSES


class DenseCorrelation(nn.Module):
    """Mỗi vị trí trên bản đồ đặc trưng mắt A được so với MỌI vị trí của mắt B (ma trận HW×HW),
    rồi lấy tổng có trọng số đặc trưng mắt B, cộng dư vào mắt A.
    Khác bài gốc: dùng tương quan cosine + nhiệt độ học được và tính ở FP32 – đặc trưng ResNet-101
    rất lớn, tích vô hướng ở FP16 bị tràn số (đã gặp NaN ở lần chạy đầu)."""

    def __init__(self, c_in, d=512):
        super().__init__()
        self.q = nn.Conv2d(c_in, d, 1)
        self.k = nn.Conv2d(c_in, d, 1)
        self.v = nn.Conv2d(c_in, c_in, 1)
        self.gamma = nn.Parameter(torch.zeros(1))      # bắt đầu = 0: chưa trộn gì, mô hình tự học mức trộn
        self.tau = nn.Parameter(torch.tensor(10.0))    # nhiệt độ của softmax trên độ tương đồng cosine

    def _attend(self, a, b):
        B, C, H, W = a.shape
        ctx = torch.autocast(device_type="cuda", enabled=False) if a.is_cuda else contextlib.nullcontext()
        with ctx:
            a, b = a.float(), b.float()
            q = F.normalize(self.q(a).flatten(2).transpose(1, 2), dim=-1)   # B,HW,d
            k = F.normalize(self.k(b).flatten(2), dim=1)                    # B,d,HW
            v = self.v(b).flatten(2).transpose(1, 2)                        # B,HW,C
            att = torch.softmax(q @ k * self.tau.clamp(1, 50), dim=-1)      # B,HW,HW
            out = (att @ v).transpose(1, 2).reshape(B, C, H, W)
            return a + self.gamma * out

    def forward(self, fl, fr):
        return self._attend(fl, fr), self._attend(fr, fl)


class BilateralTransformer(nn.Module):
    """ĐỀ XUẤT: token của cả hai mắt (+ embedding 'trái/phải' + embedding vị trí) đi chung qua
    Transformer -> mỗi token chú ý được tới cả mắt mình lẫn mắt kia trong cùng một phép tính."""

    def __init__(self, c_in, d=256, layers=2, heads=8, n_tokens=196, drop=0.1):
        super().__init__()
        self.proj = nn.Conv2d(c_in, d, 1)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.eye = nn.Parameter(torch.zeros(2, 1, 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.eye, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out_dim = d

    def _tok(self, f, eye_idx):
        t = self.proj(f).flatten(2).transpose(1, 2)  # B,HW,d
        pos = self.pos
        if pos.shape[1] != t.shape[1]:  # nội suy khi đổi kích thước ảnh
            s0, s1 = int(math.sqrt(pos.shape[1])), int(math.sqrt(t.shape[1]))
            pos = F.interpolate(pos.reshape(1, s0, s0, -1).permute(0, 3, 1, 2), size=(s1, s1),
                                mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(1, s1 * s1, -1)
        return t + pos + self.eye[eye_idx]

    def forward(self, fl, fr):
        tl, tr = self._tok(fl, 0), self._tok(fr, 1)
        n = tl.shape[1]
        h = self.norm(self.enc(torch.cat([tl, tr], 1)))
        return h[:, :n].mean(1), h[:, n:].mean(1)


class ClinicalEncoder(nn.Module):
    """5 đầu vào [tuổi chuẩn hoá, cờ thiếu tuổi, nam, nữ, cờ thiếu giới] -> 64 chiều."""

    def __init__(self, d=64, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CLIN_DIM, 32), nn.GELU(), nn.Dropout(drop), nn.Linear(32, d), nn.GELU())
        self.out_dim = d

    def forward(self, c):
        return self.net(c)


class BilateralNet(nn.Module):
    def __init__(self, backbone="convnext_tiny.fb_in1k", pretrained=True, fusion="xattn", clinical="film",
                 img_size=448, aux_eye=True, drop=0.3, drop_path=0.1, xattn_layers=2, xattn_dim=256,
                 freeze_backbone=False):
        super().__init__()
        kw = {"drop_path_rate": drop_path} if drop_path > 0 else {}
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="", **kw)
        C = self.backbone.num_features
        self.fusion, self.clinical, self.aux_eye, self.frozen = fusion, clinical, aux_eye, freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if fusion == "dcnet":
            self.corr = DenseCorrelation(C); eye_dim = C
        elif fusion == "xattn":
            self.bt = BilateralTransformer(C, d=xattn_dim, layers=xattn_layers, n_tokens=(img_size // 32) ** 2)
            eye_dim = self.bt.out_dim
        elif fusion in ("concat", "sum", "prod"):
            eye_dim = C
        else:
            raise ValueError(f"fusion không hợp lệ: {fusion}")
        pat_dim = eye_dim if fusion in ("sum", "prod") else 2 * eye_dim

        if clinical != "none":
            self.clin = ClinicalEncoder()
            if clinical == "film":
                self.film = nn.Linear(self.clin.out_dim, 2 * pat_dim)
                nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)  # khởi đầu = phép đồng nhất
            pat_dim += self.clin.out_dim

        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(pat_dim, 512), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(512, NUM_CLASSES))
        if aux_eye:
            self.eye_head = nn.Sequential(nn.Dropout(drop), nn.Linear(eye_dim, NUM_CLASSES))
        self._feats = None  # bản đồ đặc trưng cuối của backbone, dùng cho Grad-CAM

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()  # backbone đóng băng: giữ nguyên thống kê BatchNorm
        return self

    def encode_eyes(self, xl, xr):
        B = xl.shape[0]
        f = self.backbone.forward_features(torch.cat([xl, xr], 0))  # hai mắt dùng CHUNG trọng số
        if f.ndim != 4:
            raise ValueError("Chỉ hỗ trợ backbone CNN (resnet*, convnext*, efficientnet*)")
        self._feats = f
        fl, fr = f[:B], f[B:]
        if self.fusion == "dcnet":
            fl, fr = self.corr(fl, fr)
        if self.fusion == "xattn":
            return self.bt(fl, fr)
        return fl.float().mean((2, 3)), fr.float().mean((2, 3))

    def forward(self, xl, xr, clin=None):
        el, er = self.encode_eyes(xl, xr)
        if self.fusion == "sum":
            z = el + er
        elif self.fusion == "prod":
            z = el * er
        elif self.fusion == "xattn":
            z = torch.cat([torch.maximum(el, er), (el + er) / 2], 1)  # bất biến khi đổi chỗ hai mắt
        else:
            z = torch.cat([el, er], 1)
        if self.clinical != "none":
            c = self.clin(clin)
            if self.clinical == "film":
                g, b = self.film(c).chunk(2, 1)
                z = z * (1 + g) + b
            z = torch.cat([z, c], 1)
        out = {"logits": self.head(z)}
        if self.aux_eye:
            out["logits_left"] = self.eye_head(el)
            out["logits_right"] = self.eye_head(er)
        return out


def build_model(cfg, pretrained=None):
    m = cfg["model"]
    return BilateralNet(backbone=m["backbone"], pretrained=m.get("pretrained", True) if pretrained is None else pretrained,
                        fusion=m["fusion"], clinical=m["clinical"], img_size=cfg["data"]["img_size"],
                        aux_eye=m.get("aux_eye", False), drop=m.get("dropout", 0.3), drop_path=m.get("drop_path", 0.0),
                        xattn_layers=m.get("xattn_layers", 2), xattn_dim=m.get("xattn_dim", 256),
                        freeze_backbone=m.get("freeze_backbone", False))


def param_breakdown(model):
    """Số tham số (triệu) theo từng khối – trả lời câu hỏi 'phần nào chiếm nhiều tham số nhất'."""
    out = {}
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters())
        out[name] = round(n / 1e6, 3)
    out["TOTAL"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    out["TRAINABLE"] = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 3)
    return out
