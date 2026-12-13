"""Phân tích sau huấn luyện (rút kinh nghiệm từ bản cũ):
  1. Khoảng tin cậy 95% bằng bootstrap (1.000 lần) trên dự đoán gộp của mọi fold.
  2. So sánh CẶP hai thí nghiệm (paired bootstrap) -> chênh lệch có ý nghĩa thống kê không.
  3. Độ hiệu chuẩn: Brier, ECE + biểu đồ reliability.
  4. Phân tích lỗi: TP/FP/FN theo lớp, danh sách ca sai điển hình (để chọn ảnh Grad-CAM).
  5. Định vị mắt bệnh (nếu mô hình có đầu phụ mức mắt): AUC theo từng mắt.

  python analysis.py --run runs/e6_proposed_full --annotations data.xlsx
  python analysis.py --run runs/e6_proposed_full --compare runs/e2_dcnet_resnet101 --annotations data.xlsx
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.annotations import load_annotations
from src.labels import CLASSES, CLASS_NAMES
from src.metrics import calibration, odir_score
from src.utils import save_json


def load_run(run_dir, source="cv"):
    """source="cv": dự đoán gộp 3 fold trên 3.500 BN Training; "external_<tên>": tập test ngoài (external_test.py)."""
    if source != "cv":
        f = os.path.join(run_dir, "analysis", f"{source}_pred.csv")
        if not os.path.exists(f):
            raise FileNotFoundError(f"Không thấy {f} – chạy external_test.py trước")
        return pd.read_csv(f).sort_values("pid").reset_index(drop=True)
    fs = sorted(glob.glob(os.path.join(run_dir, "fold*_test_pred.csv")))
    if not fs:
        raise FileNotFoundError(f"Không thấy fold*_test_pred.csv trong {run_dir}")
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("pid").sort_values("pid").reset_index(drop=True)


def arrays(df):
    Y = df[[f"y_{c}" for c in CLASSES]].values.astype(int)
    P = df[[f"p_{c}" for c in CLASSES]].values
    TH = df[[f"th_{c}" for c in CLASSES]].values if f"th_{CLASSES[0]}" in df else np.full_like(P, 0.5)
    return Y, P, TH


def metrics(Y, P, TH):
    r = {f"odir_{k}": v for k, v in odir_score(Y, P).items()}
    B = (P > TH).astype(int)
    r["macro_f1"] = f1_score(Y, B, average="macro", zero_division=0)
    aucs = []
    for j, c in enumerate(CLASSES):
        a = roc_auc_score(Y[:, j], P[:, j]) if 0 < Y[:, j].sum() < len(Y) else np.nan
        r[f"auc_{c}"] = a; aucs.append(a)
        r[f"f1_{c}"] = f1_score(Y[:, j], B[:, j], zero_division=0)
    r["macro_auc"] = float(np.nanmean(aucs))
    r.update(calibration(Y, P))
    return r


def bootstrap(Y, P, TH, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    base = metrics(Y, P, TH)
    samples = {k: [] for k in base}
    for _ in range(n):
        i = rng.randint(0, len(Y), len(Y))
        m = metrics(Y[i], P[i], TH[i])
        for k, v in m.items():
            samples[k].append(v)
    return {k: {"value": float(base[k]), "ci_low": float(np.nanpercentile(v, 2.5)),
                "ci_high": float(np.nanpercentile(v, 97.5))} for k, v in samples.items()}


def paired_compare(dfa, dfb, n=1000, seed=0, keys=("odir_final", "odir_kappa", "macro_auc", "macro_f1")):
    common = np.intersect1d(dfa.pid, dfb.pid)
    a = dfa.set_index("pid").loc[common].reset_index(); b = dfb.set_index("pid").loc[common].reset_index()
    Ya, Pa, Ta = arrays(a); _, Pb, Tb = arrays(b)
    rng = np.random.RandomState(seed)
    ma, mb = metrics(Ya, Pa, Ta), metrics(Ya, Pb, Tb)
    diffs = {k: [] for k in keys}
    for _ in range(n):
        i = rng.randint(0, len(Ya), len(Ya))
        x, y = metrics(Ya[i], Pa[i], Ta[i]), metrics(Ya[i], Pb[i], Tb[i])
        for k in keys:
            diffs[k].append(x[k] - y[k])
    out = {}
    for k in keys:
        d = np.array(diffs[k])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out[k] = {"A": ma[k], "B": mb[k], "diff": ma[k] - mb[k], "ci_low": float(np.percentile(d, 2.5)),
                  "ci_high": float(np.percentile(d, 97.5)), "p_value": float(min(1.0, p))}
    return out, len(common)


def reliability_plot(Y, P, path):
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Hiệu chuẩn hoàn hảo")
    p, y = P.flatten(), Y.flatten()
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    xs = [p[idx == b].mean() for b in range(10) if (idx == b).any()]
    ys = [y[idx == b].mean() for b in range(10) if (idx == b).any()]
    ax.plot(xs, ys, "o-", label="Mô hình")
    ax.set_xlabel("Xác suất dự đoán"); ax.set_ylabel("Tần suất thực tế"); ax.legend(); ax.set_title("Reliability diagram")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def error_analysis(df, ann, out_dir, top=10):
    Y, P, TH = arrays(df)
    B = (P > TH).astype(int)
    meta = ann.set_index("pid")[["age", "sex", "left", "right", "left_kw", "right_kw"]]
    rows, cases = [], []
    for j, c in enumerate(CLASSES):
        tp = int(((B[:, j] == 1) & (Y[:, j] == 1)).sum()); fp = int(((B[:, j] == 1) & (Y[:, j] == 0)).sum())
        fn = int(((B[:, j] == 0) & (Y[:, j] == 1)).sum()); tn = int(((B[:, j] == 0) & (Y[:, j] == 0)).sum())
        rows.append({"Lớp": c, "Tên": CLASS_NAMES[c], "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "Độ nhạy": tp / max(1, tp + fn), "Độ đặc hiệu": tn / max(1, tn + fp)})
        for kind, mask, order in (("FN", (B[:, j] == 0) & (Y[:, j] == 1), 1), ("FP", (B[:, j] == 1) & (Y[:, j] == 0), -1)):
            idx = np.where(mask)[0]
            idx = idx[np.argsort(order * P[idx, j])][:top]  # FN: xác suất thấp nhất; FP: cao nhất
            for i in idx:
                pid = int(df.pid.iloc[i])
                m = meta.loc[pid] if pid in meta.index else {}
                cases.append({"Lớp": c, "Loại lỗi": kind, "pid": pid, "p": round(float(P[i, j]), 3),
                              "Nhãn thật": "".join(CLASSES[k] for k in range(8) if Y[i, k]),
                              "Dự đoán": "".join(CLASSES[k] for k in range(8) if B[i, k]),
                              "Tuổi": m.get("age", None), "Giới": m.get("sex", None),
                              "Ảnh trái": m.get("left", ""), "Ảnh phải": m.get("right", ""),
                              "KW trái": m.get("left_kw", ""), "KW phải": m.get("right_kw", "")})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "confusion_per_class.csv"), index=False)
    pd.DataFrame(cases).to_csv(os.path.join(out_dir, "error_cases.csv"), index=False)
    return pd.DataFrame(rows)


def laterality(df, ann, out_dir):
    """AUC phân biệt mắt bệnh / mắt lành dựa trên đầu phụ mức mắt (nhãn mắt từ keywords)."""
    if f"pL_{CLASSES[0]}" not in df:
        return None
    a = ann.set_index("pid")
    res = {}
    for c in CLASSES:
        y, p = [], []
        for _, r in df.iterrows():
            if r.pid not in a.index:
                continue
            m = a.loc[r.pid]
            if m["left_valid"]:
                y.append(m[f"left_{c}"]); p.append(r[f"pL_{c}"])
            if m["right_valid"]:
                y.append(m[f"right_{c}"]); p.append(r[f"pR_{c}"])
        y = np.array(y)
        res[c] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    save_json(res, os.path.join(out_dir, "per_eye_auc.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare", default=None, help="thư mục thí nghiệm đối chứng (B)")
    ap.add_argument("--annotations", default=None)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--source", default="cv", help='"cv" (mặc định) hoặc "external_offsite", "external_onsite"')
    a = ap.parse_args()
    out = os.path.join(a.run, "analysis" if a.source == "cv" else f"analysis/{a.source}"); os.makedirs(out, exist_ok=True)
    df = load_run(a.run, a.source)
    Y, P, TH = arrays(df)
    print(f"Gộp {len(df)} bệnh nhân từ các fold của {a.run}")

    ci = bootstrap(Y, P, TH, a.n_boot)
    save_json(ci, os.path.join(out, "bootstrap_ci.json"))
    print("\nChỉ số (95% CI, bootstrap):")
    for k in ["odir_kappa", "odir_f1", "odir_auc", "odir_final", "macro_auc", "macro_f1", "brier", "ece"] + \
             [f"auc_{c}" for c in CLASSES] + [f"f1_{c}" for c in CLASSES]:
        v = ci[k]; print(f"  {k:12s} {v['value']:.4f}  [{v['ci_low']:.4f}, {v['ci_high']:.4f}]")
    reliability_plot(Y, P, os.path.join(out, "reliability.png"))

    if a.compare:
        cmp, n = paired_compare(df, load_run(a.compare, a.source), a.n_boot)
        save_json(cmp, os.path.join(out, f"compare_vs_{os.path.basename(a.compare.rstrip('/'))}.json"))
        print(f"\nSo sánh cặp {os.path.basename(a.run)} (A) với {os.path.basename(a.compare)} (B) trên {n} bệnh nhân chung:")
        for k, v in cmp.items():
            sig = "CÓ ý nghĩa (p<0,05)" if v["p_value"] < 0.05 else "chưa có ý nghĩa"
            print(f"  {k:11s} A={v['A']:.4f} B={v['B']:.4f} Δ={v['diff']:+.4f} "
                  f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] p={v['p_value']:.3f} -> {sig}")

    if a.annotations:
        ann = load_annotations(a.annotations)
        conf = error_analysis(df, ann, out)
        print("\nPhân tích lỗi theo lớp:"); print(conf.round(3).to_string(index=False))
        lat = laterality(df, ann, out)
        if lat:
            print("\nAUC mức MẮT (định vị mắt bệnh):", {k: round(v, 3) for k, v in lat.items()})
    print(f"\nĐã lưu kết quả vào {out}/")


if __name__ == "__main__":
    main()
