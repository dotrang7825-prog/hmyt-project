"""Sinh lại các bảng số liệu của báo cáo từ file kết quả (truy vết Bảng VIII–XII).

  python make_report_tables.py --runs ../results/runs --out ../results/tables --n_boot 1000

Đầu vào: mỗi thư mục runs/<thí nghiệm>/ có summary.json, fold*_test_pred.csv, analysis/external_*_pred.csv,
analysis/clinical_importance.csv (output của train.py, external_test.py, clinical_importance.py).
Đầu ra (CSV):
  table_VIII_cv.csv            Kết quả 3-fold (trung bình ± độ lệch chuẩn qua fold)
  table_IX_X_ablation.csv      So sánh cặp bootstrap với mô hình gốc (ΔFinal, p) trên CV / off-site / on-site
  table_X_clinical_masking.csv Giấu tuổi, giới khi suy luận (A2)
  table_XI_per_class.csv       AUC, F1 từng lớp (trung bình 3 fold, ngưỡng 0,5)
  table_XII_external.csv       Off-site / on-site: Kappa, F1, AUC, Final, 95% CI
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from analysis import load_run, paired_compare
from src.labels import CLASSES

RUNS = ["e0_clinical_only", "e2_dcnet_resnet101", "e3_convnext_dcnet", "e4_convnext_xattn", "e6_proposed_full",
        "a2_full_bce", "a3_full_dcnet_fusion", "a3b_dcnet_bce", "e7b_final_no_clinical", "a1b_final_no_aux"]
# (A, B): A so với B
PAIRS = [("e3_convnext_dcnet", "e2_dcnet_resnet101"), ("e4_convnext_xattn", "e3_convnext_dcnet"),
         ("e6_proposed_full", "e4_convnext_xattn"), ("a2_full_bce", "e6_proposed_full"),
         ("a3b_dcnet_bce", "a2_full_bce"), ("e7b_final_no_clinical", "a2_full_bce"),
         ("a1b_final_no_aux", "a2_full_bce"), ("a3b_dcnet_bce", "a3_full_dcnet_fusion")]
KEYS = ["odir_kappa", "odir_f1", "odir_auc", "odir_final", "macro_f1", "macro_auc", "mAP", "ece"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../results/runs")
    ap.add_argument("--out", default="../results/tables")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = lambda r: os.path.join(a.runs, r)

    # VIII
    rows = []
    for r in RUNS:
        p = os.path.join(R(r), "summary.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        row = {"run": r}
        for k in KEYS:
            if k in s:
                row[k] = round(s[k]["mean"], 4); row[k + "_std"] = round(s[k]["std"], 4)
        pp = os.path.join(R(r), "params.json")
        if os.path.exists(pp):
            row["params_M"] = round(json.load(open(pp))["TOTAL"], 1)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table_VIII_cv.csv"), index=False)

    # XII
    rows = []
    for r in RUNS:
        for t in ("offsite", "onsite"):
            p = os.path.join(R(r), "analysis", f"external_{t}_metrics.json")
            if not os.path.exists(p):
                continue
            m = json.load(open(p)); e = m["ensemble"]; ci = m.get("ensemble_ci", {}).get("odir_final", {})
            rows.append({"run": r, "set": t, "n": m["n_patients"], **{k: round(e[k], 4) for k in KEYS},
                         "final_ci_low": round(ci.get("ci_low", np.nan), 4), "final_ci_high": round(ci.get("ci_high", np.nan), 4)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table_XII_external.csv"), index=False)

    # XI
    rows = []
    for r in ("e2_dcnet_resnet101", "e3_convnext_dcnet", "e6_proposed_full", "a2_full_bce"):
        A, F = [], []
        for i in range(3):
            d = pd.read_csv(os.path.join(R(r), f"fold{i}_test_pred.csv"))
            A.append([roc_auc_score(d[f"y_{c}"], d[f"p_{c}"]) for c in CLASSES])
            F.append([f1_score(d[f"y_{c}"], d[f"p_{c}"] >= 0.5) for c in CLASSES])
        for j, c in enumerate(CLASSES):
            rows.append({"run": r, "class": c, "auc": round(np.mean(A, 0)[j], 4), "f1_at_0.5": round(np.mean(F, 0)[j], 4)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table_XI_per_class.csv"), index=False)

    # X
    ci = os.path.join(R("a2_full_bce"), "analysis", "clinical_importance.csv")
    if os.path.exists(ci):
        pd.read_csv(ci).round(4).to_csv(os.path.join(a.out, "table_X_clinical_masking.csv"), index=False)

    # IX (+ các Δ, p trong bài)
    rows = []
    for ra, rb in PAIRS:
        for src in ("cv", "external_offsite", "external_onsite"):
            cmp, n = paired_compare(load_run(R(ra), src), load_run(R(rb), src), a.n_boot)
            for k, v in cmp.items():
                rows.append({"A": ra, "B": rb, "source": src, "n_patients": n, "metric": k,
                             **{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}})
            print(ra, "vs", rb, src, "Final Δ", cmp["odir_final"])
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table_IX_paired_comparisons.csv"), index=False)
    print("Đã ghi vào", a.out)


if __name__ == "__main__":
    main()
