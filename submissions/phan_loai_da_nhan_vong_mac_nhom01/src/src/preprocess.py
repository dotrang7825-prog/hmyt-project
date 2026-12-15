"""Tiền xử lý ảnh đáy mắt: cắt viền đen, (tuỳ chọn) CLAHE, resize vuông, lưu cache.

Chạy:  python -m src.preprocess --src "ODIR-5K/Training Images" --dst cache/img512 --size 512 [--clahe]
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def crop_black_border(img, tol=12):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def pad_to_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def apply_clahe(img, clip=2.0, grid=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def process_one(src_path, dst_path, size, clahe):
    img = cv2.imread(src_path)
    if img is None:
        return False
    img = pad_to_square(crop_black_border(img))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if clahe:
        img = apply_clahe(img)
    cv2.imwrite(dst_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    files = [f for f in os.listdir(a.src) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    jobs = [(os.path.join(a.src, f), os.path.join(a.dst, f), a.size, a.clahe) for f in files]
    with ThreadPoolExecutor(a.workers) as ex:
        ok = sum(ex.map(lambda j: process_one(*j), jobs))
    print(f"Đã xử lý {ok}/{len(files)} ảnh -> {a.dst}")


if __name__ == "__main__":
    main()
