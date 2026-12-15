"""Dò siêu tham số một cách MINH BẠCH (trả lời câu hỏi "làm sao chọn được thông số tối ưu?").

Nguyên tắc: chỉ dùng fold 0, chỉ nhìn tập VAL (eval.val_only=true), không bao giờ mở tập TEST.
Giá trị mặc định trong configs/ là điểm xuất phát lấy từ tài liệu; sweep kiểm tra lại nó có hợp lý không.

  python sweep.py --param aux_weight                 # chạy 3 giá trị của trọng số loss phụ
  python sweep.py --param lr_backbone --epochs 20    # rút ngắn để tiết kiệm GPU
  python sweep.py --summary                          # in bảng tổng hợp mọi sweep đã chạy
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import pandas as pd

BASE = "configs/e6_proposed_full.yaml"
SWEEPS = {  # tên: (khoá trong config, các giá trị thử; giá trị mặc định nằm trong danh sách)
    "aux_weight":   ("train.aux_weight", [0.1, 0.3, 0.6]),
    "lr_backbone":  ("train.lr_backbone", [5.0e-5, 1.0e-4, 2.0e-4]),
    "gamma_neg":    ("train.asl.gamma_neg", [2.0, 4.0]),
    "clin_dropout": ("data.clin_dropout", [0.0, 0.1, 0.3]),
    "img_size":     ("data.img_size", [384, 448]),
    "xattn_layers": ("model.xattn_layers", [1, 2, 4]),
}


def summary(root):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "sweep_*"))):
        f = os.path.join(d, "fold0_val_metrics.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f)); cfg = json.load(open(os.path.join(d, "config.json")))
        _, param, val = os.path.basename(d).split("__")
        rows.append({"param": param, "value": val, "val_Final": round(m["odir_final"], 4),
                     "val_macroAUC": round(m["macro_auc"], 4), "val_macroF1": round(m["macro_f1"], 4),
                     "best_epoch": m.get("best_epoch")})
    if not rows:
        print("Chưa có sweep nào."); return
    t = pd.DataFrame(rows).sort_values(["param", "value"])
    t.to_csv(os.path.join(root, "sweep_summary.csv"), index=False)
    print(t.to_string(index=False))
    print("\nChọn giá trị có val_Final cao nhất; nếu chênh < 0,005 thì giữ giá trị mặc định (khác biệt nằm trong nhiễu).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", choices=list(SWEEPS))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="ghi đè thêm, vd data.annotations=...")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary or not a.param:
        return summary(a.root)
    key, values = SWEEPS[a.param]
    for v in values:
        name = f"sweep__{a.param}__{v}"
        sets = [f"{key}={v}", "eval.val_only=true", "eval.tune_thresholds=false"] + a.extra
        if a.epochs:
            sets.append(f"train.epochs={a.epochs}")
        cmd = [sys.executable, "train.py", "--config", a.base, "--folds", "0", "--name", name, "--set", *sets]
        print(">>>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    summary(a.root)


if __name__ == "__main__":
    main()
