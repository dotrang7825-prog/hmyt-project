"""Baseline CHỈ dữ liệu lâm sàng (tuổi, giới) bằng hồi quy logistic – cho biết riêng lâm sàng
mang bao nhiêu thông tin. Không cần GPU/ảnh.

  python baseline_clinical.py --annotations data/ODIR-5K/data.xlsx --splits runs/splits.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.annotations import clinical_stats, clinical_vector, load_annotations, make_splits, train_val_test
from src.labels import CLASSES
from src.metrics import full_report
from src.utils import save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--splits", default="runs/splits.csv")
    ap.add_argument("--n_folds", type=int, default=3)
    ap.add_argument("--out", default="runs/e0_clinical_only")
    a = ap.parse_args()
    df = load_annotations(a.annotations)
    if os.path.exists(a.splits):
        df = df.merge(pd.read_csv(a.splits), on="pid", how="inner")
    else:
        df = make_splits(df, a.n_folds)
    reps = []
    for f in sorted(df.fold.unique()):
        tr, va, te = train_val_test(df, f)
        st = clinical_stats(tr)
        X = lambda d: np.stack([clinical_vector(r, st) for _, r in d.iterrows()])
        # thêm tuổi^2 để mô hình bắt quan hệ phi tuyến (bệnh tăng theo tuổi)
        Xtr, Xte = X(tr), X(te)
        Xtr = np.c_[Xtr, Xtr[:, 0] ** 2]; Xte = np.c_[Xte, Xte[:, 0] ** 2]
        P = np.zeros((len(te), len(CLASSES)))
        for j, c in enumerate(CLASSES):
            clf = LogisticRegression(max_iter=1000).fit(Xtr, tr[c].values)
            P[:, j] = clf.predict_proba(Xte)[:, 1]
        r = full_report(te[CLASSES].values, P); r["fold"] = int(f); reps.append(r)
        print(f"fold {f}: Final {r['odir_final']:.4f}  AUC {r['odir_auc']:.4f}  macroAUC {r['macro_auc']:.4f}")
    keys = ["odir_kappa", "odir_f1", "odir_auc", "odir_final", "macro_f1", "macro_auc", "mAP"] + \
           [f"auc_{c}" for c in CLASSES]
    summ = {k: {"mean": float(np.nanmean([r[k] for r in reps])), "std": float(np.nanstd([r[k] for r in reps]))}
            for k in keys}
    save_json(summ, os.path.join(a.out, "summary.json"))
    for k, v in summ.items():
        print(f"{k:12s} {v['mean']:.4f} ± {v['std']:.4f}")


if __name__ == "__main__":
    main()
