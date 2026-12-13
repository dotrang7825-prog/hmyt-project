"""Hình minh hoạ dữ liệu & tiền xử lý cho slide/báo cáo (theo nhận xét của giảng viên).

  python viz_data.py --annotations data.xlsx --raw_dir "ODIR-5K/Training Images" --out figs

Sinh ra:
  fig_label_distribution.png  – biểu đồ cột số bệnh nhân/nhãn, sắp xếp giảm dần, có % bên cạnh, tên tiếng Anh rõ ràng
  fig_labels_per_patient.png  – số nhãn trên mỗi bệnh nhân
  fig_age_by_class.png        – phân bố tuổi theo bệnh (lý do dùng dữ liệu lâm sàng)
  fig_preprocessing.png       – ẢNH GỐC và sau từng bước tiền xử lý (trước/sau)
  fig_special_cases.png       – các ảnh đặc biệt/kém chất lượng (bụi ống kính, lệch tâm, không phải đáy mắt…)
  fig_augmentation.png        – ảnh gốc + các phiên bản tăng cường (chỉ biến đổi giữ cấu trúc sinh lý)
  fig_mirror_right.png        – mắt trái, mắt phải gốc, mắt phải sau khi lật ngang cố định
  data_stats.csv              – bảng số liệu đi kèm
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.annotations import load_annotations
from src.labels import CLASSES, split_keywords
from src.preprocess import apply_clahe, crop_black_border, pad_to_square

EN = {"N": "Normal", "D": "Diabetic retinopathy", "G": "Glaucoma", "C": "Cataract",
      "A": "Age-related macular degeneration", "H": "Hypertensive retinopathy",
      "M": "Pathological myopia", "O": "Other abnormalities"}


def rgb(path):
    img = cv2.imread(path)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def fig_labels(df, out):
    n = len(df)
    cnt = df[CLASSES].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = [f"{EN[c]} ({c})" for c in cnt.index]
    bars = ax.barh(names[::-1], cnt.values[::-1], color="#3b7dd8")
    for b, v in zip(bars, cnt.values[::-1]):
        ax.text(b.get_width() + n * 0.005, b.get_y() + b.get_height() / 2, f"{v}  ({v / n * 100:.1f}%)", va="center")
    ax.set_xlabel(f"Number of patients (N = {n})"); ax.set_xlim(0, cnt.max() * 1.25)
    ax.set_title("ODIR-5K – patient-level label distribution")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(out, "fig_label_distribution.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    stats = pd.DataFrame({"label": cnt.index, "name": [EN[c] for c in cnt.index], "patients": cnt.values,
                          "percent": (cnt.values / n * 100).round(2)})
    stats.to_csv(os.path.join(out, "data_stats.csv"), index=False)

    k = df[CLASSES].sum(axis=1).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(k.index.astype(str), k.values, color="#5aa469")
    for b, v in zip(bars, k.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / n * 100:.1f}%)", ha="center", va="bottom")
    ax.set_xlabel("Number of labels per patient"); ax.set_ylabel("Patients"); ax.set_ylim(0, k.max() * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(out, "fig_labels_per_patient.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    order = cnt.index.tolist()
    data = [df.loc[df[c] == 1, "age"].dropna().values for c in order]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(order) + 1), [f"{c}\n{EN[c].split()[0]}" for c in order])
    ax.set_ylabel("Age (years)"); ax.set_title("Age distribution by disease – motivation for the clinical branch")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(out, "fig_age_by_class.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_preprocessing(df, raw_dir, out, n=3, size=448):
    pick = []
    for c in ["N", "C", "D"]:  # một ca bình thường, một ca đục thuỷ tinh thể (ảnh mờ), một ca DR
        r = df[(df[c] == 1) & (df.left_bad == 0)].head(1)
        if len(r):
            pick.append((r.iloc[0]["left"], c))
    steps = ["Original", "Crop black border", f"Pad to square + resize {size}", "CLAHE (L channel, optional)"]
    fig, axes = plt.subplots(len(pick), 4, figsize=(14, 3.6 * len(pick)))
    axes = np.atleast_2d(axes)
    for i, (f, c) in enumerate(pick):
        bgr = cv2.imread(os.path.join(raw_dir, f))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        crop = crop_black_border(bgr)
        sq = cv2.resize(pad_to_square(crop), (size, size), interpolation=cv2.INTER_AREA)
        cl = apply_clahe(sq)
        ims = [bgr, crop, sq, cl]
        caps = [f"{w}×{h}", f"{crop.shape[1]}×{crop.shape[0]}", f"{size}×{size}", f"{size}×{size}"]
        for j, (im, cap) in enumerate(zip(ims, caps)):
            ax = axes[i, j]; ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.axis("off")
            ax.set_title(f"{steps[j]}\n{cap}" if i == 0 else cap, fontsize=10)
        axes[i, 0].text(-0.05, 0.5, f"{f}\n({EN[c]})", transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_preprocessing.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_special(df, raw_dir, out):
    wanted = ["lens dust", "low image quality", "image offset", "optic disk photographically invisible",
              "no fundus image", "anterior segment image"]
    found = []
    for kw in wanted:
        for side in ("left", "right"):
            hit = df[df[f"{side}_kw"].apply(lambda t: kw in split_keywords(t))]
            if len(hit):
                found.append((kw, hit.iloc[0][side])); break
    if not found:
        return
    fig, axes = plt.subplots(1, len(found), figsize=(3.3 * len(found), 3.8))
    for ax, (kw, f) in zip(np.atleast_1d(axes), found):
        im = rgb(os.path.join(raw_dir, f))
        if im is not None:
            ax.imshow(im)
        ax.set_title(f"{kw}\n{f}", fontsize=9); ax.axis("off")
    fig.suptitle("Special / low-quality cases in ODIR-5K (red title = excluded from training)")
    for ax, (kw, _) in zip(np.atleast_1d(axes), found):
        if kw in ("no fundus image", "anterior segment image", "optic disk photographically invisible"):
            ax.title.set_color("red")
    fig.savefig(os.path.join(out, "fig_special_cases.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_augmentation(df, raw_dir, out, size=448):
    try:
        from src.dataset import build_transforms
    except ImportError:
        print("Bỏ qua fig_augmentation (thiếu torch/albumentations)"); return
    import albumentations as A
    tf = build_transforms(size, True)
    geo = A.Compose([t for t in tf.transforms if t.__class__.__name__ not in ("Normalize", "ToTensorV2")])
    r = df[(df.left_bad == 0)].iloc[0]
    bgr = cv2.imread(os.path.join(raw_dir, r["left"]))
    img = cv2.cvtColor(cv2.resize(pad_to_square(crop_black_border(bgr)), (size, size)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
    axes[0].imshow(img); axes[0].set_title("Original"); axes[0].axis("off")
    for k in range(1, 6):
        axes[k].imshow(geo(image=img)["image"]); axes[k].set_title(f"Augmented #{k}"); axes[k].axis("off")
    fig.suptitle("Augmentation: rotation ±15°, scale ±5%, shift ±3%, brightness/contrast ±15% "
                 "(no vertical flip / 90° rotation to preserve retinal anatomy)")
    fig.savefig(os.path.join(out, "fig_augmentation.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    L = rgb(os.path.join(raw_dir, r["left"])); R = rgb(os.path.join(raw_dir, r["right"]))
    if L is not None and R is not None:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for ax, im, t in zip(axes, [L, R, R[:, ::-1]], ["Left eye (original)", "Right eye (original)",
                                                       "Right eye – horizontally mirrored\n(same orientation as left)"]):
            ax.imshow(im); ax.set_title(t); ax.axis("off")
        fig.savefig(os.path.join(out, "fig_mirror_right.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_splits(train_df, root, out):
    """So sánh phân bố nhãn của 3 tập Training / Off-site / On-site (%, số BN)."""
    sets = {"Training": train_df}
    for name, folder, f in (("Off-site test", "Off-site Test Set", "off-site test annotation (English).xlsx"),
                            ("On-site test", "On-site Test Set", "on-site test annotation (English).xlsx")):
        p = os.path.join(root, folder, "Annotation", f)
        if os.path.exists(p):
            sets[name] = load_annotations(p)
    rows = []
    for name, d in sets.items():
        r = {"Tập": name, "Bệnh nhân": len(d), "Ảnh": 2 * len(d)}
        for c in CLASSES:
            r[c] = f"{int(d[c].sum())} ({d[c].mean() * 100:.1f}%)"
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "split_stats.csv"), index=False)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / len(sets); x = np.arange(len(CLASSES))
    for i, (name, d) in enumerate(sets.items()):
        v = d[CLASSES].mean().values * 100
        b = ax.bar(x + i * w, v, w, label=f"{name} (N = {len(d)})")
        for xi, vi in zip(x + i * w, v):
            ax.text(xi, vi + 0.5, f"{vi:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x + w * (len(sets) - 1) / 2, [f"{c}\n{EN[c].split()[0]}" for c in CLASSES])
    ax.set_ylabel("% of patients"); ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Label distribution in OIA-ODIR splits")
    fig.savefig(os.path.join(out, "fig_split_distribution.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--raw_dir", required=True, help="thư mục ảnh GỐC (Training Images)")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--oia_root", default=None, help="thư mục gốc OIA-ODIR -> thêm bảng/hình phân bố nhãn 3 tập")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_annotations(a.annotations)
    fig_labels(df, a.out)
    fig_preprocessing(df, a.raw_dir, a.out)
    fig_special(df, a.raw_dir, a.out)
    fig_augmentation(df, a.raw_dir, a.out)
    if a.oia_root:
        fig_splits(df, a.oia_root, a.out)
    print("Đã lưu hình vào", a.out)


if __name__ == "__main__":
    main()
