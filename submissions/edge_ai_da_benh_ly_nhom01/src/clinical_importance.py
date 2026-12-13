"""Dữ liệu lâm sàng thực sự đóng góp bao nhiêu? – KHÔNG cần huấn luyện lại.

Dùng chính các checkpoint của một thí nghiệm có nhánh lâm sàng (vd. E6), đánh giá lại tập TEST của
từng fold trong 5 kịch bản:
  full         : đầu vào đầy đủ
  mask_age     : giấu tuổi (như bệnh án thiếu tuổi)
  mask_sex     : giấu giới
  mask_all     : giấu cả hai
  shuffle_age  : xáo trộn tuổi giữa các bệnh nhân (giữ phân bố, phá liên hệ tuổi–bệnh)
Mức giảm điểm so với "full" = mức mô hình dựa vào thông tin đó. Kết hợp với E6 ↔ E7 (huấn luyện
lại không có lâm sàng) để trả lời câu hỏi "bỏ thành phần này đi thì ảnh hưởng gì".

  python clinical_importance.py --run runs/e6_proposed_full
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from src.annotations import clinical_stats, train_val_test
from src.engine import load_checkpoint, make_loader, predict, prepare_df
from src.labels import CLASSES
from src.metrics import full_report
from src.utils import get_device, save_json

SCEN = ["full", "mask_age", "mask_sex", "mask_all", "shuffle_age"]


def apply(te, s, seed=0):
    te = te.copy()
    if s in ("mask_age", "mask_all"):
        te["age"] = np.nan
    if s in ("mask_sex", "mask_all"):
        te["sex"] = np.nan
    if s == "shuffle_age":
        te["age"] = te["age"].sample(frac=1.0, random_state=seed).values
    return te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cfg, vd data.image_dir=...")
    a = ap.parse_args()
    dev = get_device()
    cks = sorted(glob.glob(os.path.join(a.run, "fold*_best.pt")))
    if not cks:
        raise FileNotFoundError("Không thấy checkpoint fold*_best.pt – chạy script này NGAY SAU train.py trong cùng phiên")
    rows = []
    for ck in cks:
        fold = int(os.path.basename(ck)[4])
        model, cfg, stats = load_checkpoint(ck, dev)
        for ov in a.set:
            k, v = ov.split("=", 1); d = cfg
            for kk in k.split(".")[:-1]:
                d = d[kk]
            d[k.split(".")[-1]] = v
        if cfg["model"]["clinical"] == "none":
            raise SystemExit("Thí nghiệm này không có nhánh lâm sàng.")
        df = prepare_df(cfg, verbose=False)
        _, _, te = train_val_test(df, fold, cfg["data"].get("val_frac", 0.1), cfg["seed"])
        for s in SCEN:
            r = predict(model, make_loader(cfg, apply(te, s), False, stats), dev, amp=dev.type == "cuda")
            rep = full_report(r["y"], r["p"])
            rows.append({"fold": fold, "scenario": s, "Final": rep["odir_final"], "macro_AUC": rep["macro_auc"],
                         "macro_F1": rep["macro_f1"], **{f"AUC_{c}": rep[f"auc_{c}"] for c in CLASSES}})
            print(f"fold {fold} {s:12s} Final {rep['odir_final']:.4f} macroAUC {rep['macro_auc']:.4f} "
                  f"AUC_C {rep['auc_C']:.3f} AUC_A {rep['auc_A']:.3f}")
    t = pd.DataFrame(rows)
    m = t.groupby("scenario").mean(numeric_only=True).drop(columns="fold").reindex(SCEN)
    delta = (m - m.loc["full"]).add_prefix("Δ")
    out = os.path.join(a.run, "analysis"); os.makedirs(out, exist_ok=True)
    t.to_csv(os.path.join(out, "clinical_importance_per_fold.csv"), index=False)
    pd.concat([m, delta], axis=1).to_csv(os.path.join(out, "clinical_importance.csv"))
    print("\nTrung bình các fold (Δ = thay đổi so với đầu vào đầy đủ; âm = mô hình dựa vào thông tin đó):")
    print(pd.concat([m[["Final", "macro_AUC", "AUC_C", "AUC_A", "AUC_M"]],
                     delta[["ΔFinal", "Δmacro_AUC", "ΔAUC_C", "ΔAUC_A", "ΔAUC_M"]]], axis=1).round(4).to_string())
    save_json(m.to_dict(), os.path.join(out, "clinical_importance.json"))


if __name__ == "__main__":
    main()
