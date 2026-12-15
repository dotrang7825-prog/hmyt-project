"""Đọc file nhãn ODIR-5K, tạo bảng mức bệnh nhân và chia fold (không cần torch)."""
import os
import numpy as np
import pandas as pd

from .labels import CLASSES, eye_labels_from_keywords

COLS = {
    "id": "ID", "age": "Patient Age", "sex": "Patient Sex",
    "lf": "Left-Fundus", "rf": "Right-Fundus",
    "lk": "Left-Diagnostic Keywords", "rk": "Right-Diagnostic Keywords",
}


def load_annotations(path):
    """Hỗ trợ data.xlsx gốc (1 dòng/bệnh nhân) và full_df.csv của Kaggle (1 dòng/ảnh)."""
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [v for v in COLS.values() if v not in df.columns] + [c for c in CLASSES if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột trong file nhãn: {missing}")
    df = df.drop_duplicates(subset=[COLS["id"]]).reset_index(drop=True)  # full_df.csv có 2 dòng/bệnh nhân

    out = pd.DataFrame({
        "pid": df[COLS["id"]].astype(int),
        "age": pd.to_numeric(df[COLS["age"]], errors="coerce"),
        "sex": df[COLS["sex"]].astype(str).str.strip().str.lower().map({"male": 1, "female": 0}),
        "left": df[COLS["lf"]].astype(str).str.strip(),
        "right": df[COLS["rf"]].astype(str).str.strip(),
        "left_kw": df[COLS["lk"]], "right_kw": df[COLS["rk"]],
    })
    for c in CLASSES:
        out[c] = df[c].astype(int)

    # Nhãn phụ mức mắt từ từ khoá
    for side in ("left", "right"):
        parsed = out[f"{side}_kw"].apply(eye_labels_from_keywords)
        mat = np.array([p[0] for p in parsed])
        for j, c in enumerate(CLASSES):
            out[f"{side}_{c}"] = mat[:, j]
        out[f"{side}_valid"] = [p[1] for p in parsed]
        out[f"{side}_bad"] = [p[2] for p in parsed]

    # Tuổi ngoài khoảng hợp lý -> coi như thiếu
    out.loc[(out["age"] < 1) | (out["age"] > 100), "age"] = np.nan
    return out


def check_images(df, image_dir, drop_missing=True):
    ok = df["left"].apply(lambda f: os.path.exists(os.path.join(image_dir, f))) & \
         df["right"].apply(lambda f: os.path.exists(os.path.join(image_dir, f)))
    n_miss = int((~ok).sum())
    if n_miss:
        print(f"[cảnh báo] {n_miss} bệnh nhân thiếu ảnh trong {image_dir}")
    return df[ok].reset_index(drop=True) if drop_missing else df


def iterative_stratification(Y, n_folds, seed=42):
    """Chia fold phân tầng đa nhãn (Sechidis et al., 2011) ở MỨC BỆNH NHÂN.
    Trả về mảng fold_id độ dài N."""
    rng = np.random.RandomState(seed)
    Y = np.asarray(Y).astype(int)
    n, k = Y.shape
    ratios = np.full(n_folds, 1.0 / n_folds)
    desired = ratios * n
    desired_lab = np.outer(ratios, Y.sum(0)).astype(float)
    fold = -np.ones(n, dtype=int)
    remaining = np.ones(n, dtype=bool)
    while remaining.any():
        lab_counts = Y[remaining].sum(0).astype(float)
        if lab_counts.sum() == 0:  # các mẫu không nhãn còn lại
            for i in np.where(remaining)[0]:
                f = int(np.argmax(desired + rng.rand(n_folds) * 1e-6))
                fold[i] = f; desired[f] -= 1; remaining[i] = False
            break
        lab_counts[lab_counts == 0] = np.inf
        l = int(np.argmin(lab_counts))
        idx = np.where(remaining & (Y[:, l] == 1))[0]
        rng.shuffle(idx)
        for i in idx:
            cand = np.where(desired_lab[:, l] == desired_lab[:, l].max())[0]
            if len(cand) > 1:
                cand = cand[desired[cand] == desired[cand].max()]
            f = int(rng.choice(cand))
            fold[i] = f
            remaining[i] = False
            desired_lab[f] -= Y[i]
            desired[f] -= 1
    return fold


def make_splits(df, n_folds=3, val_frac=0.1, seed=42):
    """Thêm cột 'fold' (tập test của từng vòng CV). Tập val lấy từ phần train ở mỗi vòng."""
    df = df.copy()
    df["fold"] = iterative_stratification(df[CLASSES].values, n_folds, seed)
    return df


def train_val_test(df, test_fold, val_frac=0.1, seed=42):
    test = df[df.fold == test_fold].reset_index(drop=True)
    rest = df[df.fold != test_fold].reset_index(drop=True)
    n_val_folds = max(2, int(round(1 / val_frac)))
    vf = iterative_stratification(rest[CLASSES].values, n_val_folds, seed + test_fold)
    val = rest[vf == 0].reset_index(drop=True)
    train = rest[vf != 0].reset_index(drop=True)
    return train, val, test


def clinical_stats(train_df):
    """Thống kê chuẩn hoá tuổi CHỈ tính trên tập train (tránh rò rỉ)."""
    a = train_df["age"].dropna()
    return {"age_mean": float(a.mean()), "age_std": float(a.std() + 1e-6)}


def clinical_vector(row, stats):
    """[tuổi_chuẩn_hoá, cờ_thiếu_tuổi, nam, nữ, cờ_thiếu_giới] – 5 chiều."""
    age = row["age"]
    age_missing = 1.0 if pd.isna(age) else 0.0
    age_z = 0.0 if age_missing else (float(age) - stats["age_mean"]) / stats["age_std"]
    sex = row["sex"]
    sex_missing = 1.0 if pd.isna(sex) else 0.0
    male = 0.0 if sex_missing else float(sex == 1)
    female = 0.0 if sex_missing else float(sex == 0)
    return np.array([age_z, age_missing, male, female, sex_missing], dtype=np.float32)


CLIN_DIM = 5
