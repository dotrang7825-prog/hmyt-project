"""Gộp kết quả mọi thí nghiệm thành bảng cho slide/báo cáo (CSV + Markdown + LaTeX).
Giá trị tốt nhất mỗi cột được IN ĐẬM (theo nhận xét giảng viên). Có dòng số liệu công bố của bài gốc DCNet.

  python summarize.py --runs runs
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from src.labels import CLASSES

COLS = [("odir_kappa", "Kappa"), ("odir_f1", "F1"), ("odir_auc", "AUC"), ("odir_final", "Final"),
        ("macro_auc", "Macro-AUC"), ("macro_f1", "Macro-F1"), ("mAP", "mAP")]
LOWER_BETTER = set()
PUBLISHED = {"Thí nghiệm": "DCNet – số liệu công bố [9]", "#fold": "–", "Kappa": 0.637, "F1": 0.913, "AUC": 0.930, "Final": 0.827}
ORDER = ["e0_clinical_only", "e1_li2021_resnet50_sum", "e2_dcnet_resnet101", "e3_convnext_dcnet", "e3b_effnetb3_dcnet",
         "e4_convnext_xattn", "e5_xattn_clin_concat", "e5b_xattn_clin_film", "e6_proposed_full", "e7_full_no_clinical",
         "a1_full_no_aux", "a2_full_bce", "a3_full_dcnet_fusion", "a4_full_frozen_backbone"]


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "fold*_test_metrics.json")))
    if fs:
        return [json.load(open(f)) for f in fs]
    s = os.path.join(d, "summary.json")
    if os.path.exists(s) and "e0" in d:
        js = json.load(open(s))
        return [{k: v["mean"] for k, v in js.items()}]
    return None


def fmt_table(rows, bold=True):
    t = pd.DataFrame(rows)
    first = [c for c in ["Thí nghiệm", "#fold"] + [n for _, n in COLS] if c in t]
    t = t[first + [c for c in t.columns if c not in first]].astype(object).where(t.notna(), "–")
    md, tex = t.copy(), t.copy()
    if not bold:
        return md, _tex_escape(tex)
    for _, n in COLS:
        if n not in t:
            continue
        vals = pd.to_numeric(t[n].astype(str).str.split(" ").str[0], errors="coerce")
        if vals.notna().sum() == 0:
            continue
        i = vals.idxmax()
        md.loc[i, n] = f"**{t.loc[i, n]}**"; tex.loc[i, n] = f"\\textbf{{{t.loc[i, n]}}}"
    return md, _tex_escape(tex)


def _tex_escape(t):
    t = t.copy()
    for c in t.columns:
        t[c] = t[c].astype(str).str.replace("_", "\\_", regex=False).str.replace("±", "$\\pm$", regex=False) \
            .str.replace("Δ", "$\\Delta$", regex=False)
    t.columns = [str(c).replace("_", "\\_").replace("Δ", "$\\Delta$").replace("#", "\\#") for c in t.columns]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    found = {os.path.basename(d): load(d) for d in glob.glob(os.path.join(a.runs, "*")) if os.path.isdir(d)}
    found = {k: v for k, v in found.items() if v}
    names = [n for n in ORDER if n in found] + sorted(n for n in found if n not in ORDER and not n.startswith("sweep"))
    main_rows, loo_rows, cls_rows, prm_rows = [], [], [], []
    for n in names:
        reps = found[n]
        row = {"Thí nghiệm": n, "#fold": len(reps)}
        for k, c in COLS:
            v = [r.get(k, np.nan) for r in reps]
            row[c] = f"{np.nanmean(v):.4f}" + (f" ± {np.nanstd(v):.4f}" if len(v) > 1 else "")
        if reps[0].get("odirTh_final") is not None:
            v = [r["odirTh_final"] for r in reps]; row["Final@ngưỡng tối ưu"] = f"{np.mean(v):.4f} ± {np.std(v):.4f}"
        if "brier" in reps[0]:
            row["Brier"] = f"{np.mean([r['brier'] for r in reps]):.4f}"; row["ECE"] = f"{np.mean([r['ece'] for r in reps]):.4f}"
        if n.startswith("a") or n in ("e6_proposed_full", "e7_full_no_clinical"):
            loo_rows.append(dict(row))
        if not n.startswith("a"):
            main_rows.append(dict(row))
        cls_rows.append({"Thí nghiệm": n, **{f"AUC_{c}": round(float(np.nanmean([r.get(f'auc_{c}', np.nan) for r in reps])), 4)
                                            for c in CLASSES}})
        p = os.path.join(a.runs, n, "params.json")
        if os.path.exists(p):
            prm_rows.append({"Thí nghiệm": n, **json.load(open(p))})
    if not names:
        print("Chưa có kết quả trong", a.runs); return
    # Test ngoài (external_test.py): trung bình xác suất 3 fold trên off-site / on-site
    ext_rows = []
    for n in names:
        for split in ("offsite", "onsite"):
            f = os.path.join(a.runs, n, "analysis", f"external_{split}_metrics.json")
            if os.path.exists(f):
                js = json.load(open(f)); e = js["ensemble"]; ci = js.get("ensemble_ci", {})
                row = {"Thí nghiệm": n, "Tập": "Off-site (500 BN)" if split == "offsite" else "On-site (1.000 BN)"}
                for k, c in COLS:
                    row[c] = f"{e[k]:.4f}"
                if "odir_final" in ci:
                    row["Final 95% CI"] = f"[{ci['odir_final']['ci_low']:.3f}, {ci['odir_final']['ci_high']:.3f}]"
                ext_rows.append(row)
    main_rows.insert(0, PUBLISHED)

    # Δ so với E6 cho bảng bỏ-một
    if any(r["Thí nghiệm"] == "e6_proposed_full" for r in loo_rows):
        ref = float(next(r for r in loo_rows if r["Thí nghiệm"] == "e6_proposed_full")["Final"].split(" ")[0])
        for r in loo_rows:
            r["ΔFinal so với E6"] = f"{float(r['Final'].split(' ')[0]) - ref:+.4f}"

    out_md = ["# Kết quả (trung bình ± độ lệch chuẩn qua 3 fold; ngưỡng 0,5; in đậm = tốt nhất cột)\n"]
    blocks = [("1. Chuỗi cải tiến E0→E7 (mỗi bước thêm một thay đổi)", main_rows),
              ("2. Bỏ-một-thành-phần khỏi mô hình đầy đủ E6", loo_rows),
              ("3. AUC theo từng lớp", cls_rows), ("4. Số tham số (triệu) theo khối", prm_rows),
              ("6. Test ngoài OIA-ODIR: off-site và on-site (trung bình xác suất 3 fold)", ext_rows)]
    for title, rows in blocks:
        if not rows:
            continue
        md, tex = fmt_table(rows, bold=title[0] in "126")
        out_md += [f"\n## {title}\n", md.to_markdown(index=False), "\n"]
        slug = title.split(" ")[0].strip(".")
        pd.DataFrame(rows).to_csv(os.path.join(a.runs, f"table{slug}.csv"), index=False)
        tex.to_latex(os.path.join(a.runs, f"table{slug}.tex"), index=False, escape=False)
        print(f"\n{title}\n" + pd.DataFrame(rows).to_string(index=False))
    sw = os.path.join(a.runs, "sweep_summary.csv")
    if os.path.exists(sw):
        out_md += ["\n## 5. Dò thông số (fold 0, chỉ tập VAL)\n", pd.read_csv(sw).to_markdown(index=False), "\n"]
    open(os.path.join(a.runs, "results.md"), "w", encoding="utf-8").write("\n".join(out_md))
    print(f"\nĐã lưu {a.runs}/results.md và table*.csv / table*.tex")


if __name__ == "__main__":
    main()
