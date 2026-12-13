"""Thước đo chính thức ODIR-2019 + các thước đo bổ sung."""
import numpy as np
from sklearn.metrics import (cohen_kappa_score, f1_score, roc_auc_score,
                             average_precision_score)

from .labels import CLASSES


def odir_score(y_true, y_prob, threshold=0.5):
    """Giống mã đánh giá chính thức của ODIR: làm phẳng ma trận N×8,
    Kappa và F1 trên nhãn nhị phân (ngưỡng 0.5), AUC trên xác suất,
    Final = (Kappa + F1 + AUC) / 3."""
    gt = np.asarray(y_true).flatten()
    pr = np.asarray(y_prob).flatten()
    th = np.asarray(threshold)
    if th.ndim == 1:  # ngưỡng riêng từng lớp
        pb = (np.asarray(y_prob) > th[None, :]).astype(int).flatten()
    else:
        pb = (pr > float(th)).astype(int)
    kappa = cohen_kappa_score(gt, pb)
    f1 = f1_score(gt, pb, average="micro")
    auc = roc_auc_score(gt, pr)
    return {"kappa": kappa, "f1": f1, "auc": auc, "final": (kappa + f1 + auc) / 3}


def full_report(y_true, y_prob, thresholds=None):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    th = 0.5 if thresholds is None else np.asarray(thresholds)
    res = {f"odir_{k}": v for k, v in odir_score(y_true, y_prob, 0.5).items()}
    if thresholds is not None:
        res.update({f"odirTh_{k}": v for k, v in odir_score(y_true, y_prob, th).items()})
    pb = (y_prob > (th if np.ndim(th) == 0 else th[None, :])).astype(int)
    res["macro_f1"] = f1_score(y_true, pb, average="macro", zero_division=0)
    aucs, aps = [], []
    for j, c in enumerate(CLASSES):
        if y_true[:, j].min() == y_true[:, j].max():
            a = ap = float("nan")
        else:
            a = roc_auc_score(y_true[:, j], y_prob[:, j])
            ap = average_precision_score(y_true[:, j], y_prob[:, j])
        res[f"auc_{c}"] = a; res[f"ap_{c}"] = ap
        res[f"f1_{c}"] = f1_score(y_true[:, j], pb[:, j], zero_division=0)
        aucs.append(a); aps.append(ap)
    res["macro_auc"] = float(np.nanmean(aucs))
    res.update(calibration(y_true, y_prob))
    res["mAP"] = float(np.nanmean(aps))
    return res


def tune_thresholds(y_true, y_prob, grid=None):
    """Tìm ngưỡng tối ưu F1 cho từng lớp trên tập VALIDATION."""
    grid = np.linspace(0.05, 0.95, 37) if grid is None else grid
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    ths = []
    for j in range(y_true.shape[1]):
        best, bt = -1, 0.5
        for t in grid:
            s = f1_score(y_true[:, j], (y_prob[:, j] > t).astype(int), zero_division=0)
            if s > best:
                best, bt = s, t
        ths.append(float(bt))
    return np.array(ths)


def calibration(y_true, y_prob, n_bins=10):
    """Độ hiệu chuẩn: Brier score và ECE (trung bình các lớp). Càng thấp càng tốt."""
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    brier = float(np.mean((y_prob - y_true) ** 2))
    eces = []
    bins = np.linspace(0, 1, n_bins + 1)
    for j in range(y_true.shape[1]):
        p, y = y_prob[:, j], y_true[:, j]
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        e = 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                e += m.mean() * abs(p[m].mean() - y[m].mean())
        eces.append(e)
    return {"brier": brier, "ece": float(np.mean(eces))}
