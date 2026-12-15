"""Hàm mất mát đa nhãn: BCE, Focal, Asymmetric Loss (ASL) + loss phụ mức mắt."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    """Ridnik et al., ICCV 2021. Giảm ảnh hưởng của mẫu âm dễ (rất nhiều trong đa nhãn)."""

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gn, self.gp, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, y):
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip > 0 else p
        lp = y * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gp
        ln = (1 - y) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gn
        return -(lp + ln).sum(1).mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.g, self.a = gamma, alpha

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p = torch.sigmoid(logits)
        pt = y * p + (1 - y) * (1 - p)
        at = y * self.a + (1 - y) * (1 - self.a)
        return (at * (1 - pt) ** self.g * bce).sum(1).mean()


class BCE(nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        self.register_buffer("pw", pos_weight if pos_weight is not None else None)

    def forward(self, logits, y):
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pw)


def build_loss(cfg, pos_weight=None):
    name = cfg["train"]["loss"]
    if name == "bce":
        return BCE(pos_weight)
    if name == "focal":
        return FocalLoss()
    if name == "asl":
        return AsymmetricLoss(**cfg["train"].get("asl", {}))
    raise ValueError(name)


class TotalLoss(nn.Module):
    """L = L_bệnh_nhân + λ · (L_mắt_trái + L_mắt_phải)/2  (loss mắt có mask)."""

    def __init__(self, crit, aux_weight=0.0):
        super().__init__()
        self.crit, self.w = crit, aux_weight

    def _masked(self, logits, y, m):
        if m.sum() == 0:
            return logits.sum() * 0
        idx = m > 0
        return self.crit(logits[idx], y[idx])

    def forward(self, out, batch):
        loss = self.crit(out["logits"], batch["y"])
        parts = {"patient": loss.item()}
        if self.w > 0 and "logits_left" in out:
            la = self._masked(out["logits_left"], batch["y_left"], batch["m_left"])
            ra = self._masked(out["logits_right"], batch["y_right"], batch["m_right"])
            aux = (la + ra) / 2
            loss = loss + self.w * aux
            parts["eye"] = aux.item()
        return loss, parts
