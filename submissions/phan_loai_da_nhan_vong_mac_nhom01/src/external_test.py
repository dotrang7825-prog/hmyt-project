"""Đánh giá trên TẬP TEST NGOÀI của OIA-ODIR (off-site 500 BN, on-site 1.000 BN) – KHÔNG huấn luyện lại.

Mô hình được huấn luyện bằng 3-fold CV trên 3.500 BN Training. Tập off-site / on-site do ban tổ chức
tách riêng từ đầu, mô hình CHƯA TỪNG thấy -> kiểm định ngoài, so được với benchmark Li et al. 2021 [4].

Với mỗi tập ngoài:
  - mỗi checkpoint fold dự đoán riêng  -> chỉ số từng fold, trung bình ± độ lệch chuẩn
  - trung bình xác suất 3 fold (trọng số bằng nhau, KHÔNG tinh chỉnh) -> chỉ số "trung bình 3 fold"
  - 95% CI bootstrap cho kết quả trung bình 3 fold
Không loại ca nào ở tập test ngoài (giữ nguyên như benchmark để so sánh).

  # ảnh test đã tiền xử lý vào cache/offsite512 và cache/onsite512 bằng src/preprocess.py
  python external_test.py --run runs/e6_proposed_full --oia_root "/kaggle/input/.../oia-odir-dataset"
  # checkpoint ở thư mục chỉ đọc (output của Version Kaggle trước):
  python external_test.py --run /kaggle/input/.../runs/e2_dcnet_resnet101 --out runs/e2_dcnet_resnet101 --oia_root "..."
"""
import argparse
import copy
import glob
import os

import numpy as np
import pandas as pd

from src.annotations import check_images, load_annotations
from src.engine import load_checkpoint, make_loader, predict
from src.labels import CLASSES
from src.metrics import full_report
from src.utils import get_device, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="thư mục có fold*_best.pt")
    ap.add_argument("--out", default=None, help="nơi ghi kết quả (mặc định = --run)")
    ap.add_argument("--ext", nargs="+", default=[], help='"tên=đường_dẫn_nhãn.xlsx|thư_mục_ảnh_đã_tiền_xử_lý"')
    ap.add_argument("--oia_root", default=None, help="thư mục gốc bộ OIA-ODIR (có 'Off-site Test Set', 'On-site Test Set')")
    ap.add_argument("--cache", default="cache", help="nơi chứa ảnh test đã tiền xử lý: <cache>/offsite512, <cache>/onsite512")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    if a.oia_root:
        for name, folder, f in (("offsite", "Off-site Test Set", "off-site test annotation (English).xlsx"),
                                ("onsite", "On-site Test Set", "on-site test annotation (English).xlsx")):
            a.ext.append(f"{name}={os.path.join(a.oia_root, folder, 'Annotation', f)}|{os.path.join(a.cache, name + '512')}")
    if not a.ext:
        raise SystemExit("Cần --ext hoặc --oia_root")
    out_root = a.out or a.run
    out = os.path.join(out_root, "analysis"); os.makedirs(out, exist_ok=True)
    dev = get_device()
    cks = sorted(glob.glob(os.path.join(a.run, "fold*_best.pt")))
    if not cks:
        raise FileNotFoundError(f"Không thấy fold*_best.pt trong {a.run}")
    models = [load_checkpoint(c, dev) for c in cks]
    summary = {}
    for spec in a.ext:
        name, rest = spec.split("=", 1)
        ann, img_dir = rest.split("|", 1)
        df = check_images(load_annotations(ann), img_dir)
        print(f"\n===== Tập ngoài '{name}': {len(df)} bệnh nhân ({img_dir}) =====")
        probs, per_fold, eyes = [], [], []
        for (model, cfg, stats), ck in zip(models, cks):
            c = copy.deepcopy(cfg); c["data"]["image_dir"] = img_dir; c["data"]["num_workers"] = 2
            r = predict(model, make_loader(c, df, False, stats), dev, amp=dev.type == "cuda")
            rep = full_report(r["y"], r["p"])
            per_fold.append(rep); probs.append(r["p"]); eyes.append((r.get("pL"), r.get("pR")))
            print(f"  {os.path.basename(ck)}: Kappa {rep['odir_kappa']:.4f} F1 {rep['odir_f1']:.4f} "
                  f"AUC {rep['odir_auc']:.4f} Final {rep['odir_final']:.4f} | macroAUC {rep['macro_auc']:.4f}")
        y, pid = r["y"], r["pid"]
        p = np.mean(probs, 0)
        ens = full_report(y, p)
        print(f"  TRUNG BÌNH 3 FOLD: Kappa {ens['odir_kappa']:.4f} F1 {ens['odir_f1']:.4f} AUC {ens['odir_auc']:.4f} "
              f"Final {ens['odir_final']:.4f} | macroAUC {ens['macro_auc']:.4f} macroF1 {ens['macro_f1']:.4f} mAP {ens['mAP']:.4f}")
        # lưu dự đoán (cùng định dạng fold*_test_pred.csv -> analysis.py --source dùng được)
        d = pd.DataFrame(p, columns=[f"p_{c}" for c in CLASSES]); d.insert(0, "pid", pid)
        for j, cl in enumerate(CLASSES):
            d[f"y_{cl}"] = y[:, j]
        if eyes[0][0] is not None:
            pl = np.mean([e[0] for e in eyes], 0); pr = np.mean([e[1] for e in eyes], 0)
            for j, cl in enumerate(CLASSES):
                d[f"pL_{cl}"] = pl[:, j]; d[f"pR_{cl}"] = pr[:, j]
        d["fold"] = -1
        d.to_csv(os.path.join(out, f"external_{name}_pred.csv"), index=False)
        keys = ["odir_kappa", "odir_f1", "odir_auc", "odir_final", "macro_auc", "macro_f1", "mAP", "brier", "ece"] + \
               [f"auc_{c}" for c in CLASSES] + [f"f1_{c}" for c in CLASSES]
        res = {"n_patients": int(len(df)), "ensemble": {k: float(ens[k]) for k in keys},
               "per_fold_mean": {k: float(np.nanmean([f[k] for f in per_fold])) for k in keys},
               "per_fold_std": {k: float(np.nanstd([f[k] for f in per_fold])) for k in keys}}
        if a.n_boot:
            from analysis import arrays, bootstrap
            Y, P, TH = arrays(d)
            res["ensemble_ci"] = bootstrap(Y, P, TH, a.n_boot)
        save_json(res, os.path.join(out, f"external_{name}_metrics.json"))
        summary[name] = res["ensemble"]
    save_json(summary, os.path.join(out, "external_summary.json"))
    print(f"\nĐã lưu vào {out}/external_*")


if __name__ == "__main__":
    main()
