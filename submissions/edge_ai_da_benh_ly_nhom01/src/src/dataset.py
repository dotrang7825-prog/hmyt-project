"""Dataset PyTorch: mỗi mẫu = 1 bệnh nhân (ảnh trái, ảnh phải, vector lâm sàng, nhãn)."""
import os

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from .annotations import clinical_vector
from .labels import CLASSES

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transforms(size, train):
    if train:
        return A.Compose([
            A.Resize(size, size),
            # Chỉ biến đổi giữ cấu trúc sinh lý: xoay nhỏ (≈ nghiêng đầu khi chụp), dịch/thu phóng nhẹ.
            # KHÔNG lật dọc / xoay 90°: đảo vị trí cung mạch trên–dưới, hoàng điểm – gai thị.
            # Mắt phải được lật ngang CỐ ĐỊNH (mirror_right) để giống hướng giải phẫu của mắt trái.
            A.Affine(scale=(0.95, 1.05), translate_percent=(-0.03, 0.03), rotate=(-15, 15), p=0.7),
            A.RandomBrightnessContrast(0.15, 0.15, p=0.5),
                        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            A.Normalize(MEAN, STD),
            ToTensorV2(),
        ])
    return A.Compose([A.Resize(size, size), A.Normalize(MEAN, STD), ToTensorV2()])


class ODIRPairDataset(Dataset):
    def __init__(self, df, image_dir, size, train, clin_stats, mirror_right=True,
                 clin_dropout=0.0, swap_prob=0.0):
        self.df = df.reset_index(drop=True)
        self.dir = image_dir
        self.tf = build_transforms(size, train)
        self.train = train
        self.stats = clin_stats
        self.mirror_right = mirror_right
        self.clin_dropout = clin_dropout
        self.swap_prob = swap_prob

    def __len__(self):
        return len(self.df)

    def _load(self, fname, mirror):
        img = cv2.imread(os.path.join(self.dir, fname))
        if img is None:
            raise FileNotFoundError(os.path.join(self.dir, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if mirror:  # lật mắt phải để đĩa thị cùng phía với mắt trái -> backbone dùng chung dễ học
            img = img[:, ::-1].copy()
        return self.tf(image=img)["image"]

    def __getitem__(self, i):
        r = self.df.iloc[i]
        xl = self._load(r["left"], False)
        xr = self._load(r["right"], self.mirror_right)
        clin = clinical_vector(r, self.stats)
        if self.train and self.clin_dropout > 0 and np.random.rand() < self.clin_dropout:
            clin = np.array([0, 1, 0, 0, 1], dtype=np.float32)  # giả lập thiếu dữ liệu lâm sàng
        y = r[CLASSES].values.astype(np.float32)
        yl = r[[f"left_{c}" for c in CLASSES]].values.astype(np.float32)
        yr = r[[f"right_{c}" for c in CLASSES]].values.astype(np.float32)
        ml = np.float32(r["left_valid"]); mr = np.float32(r["right_valid"])
        if self.train and self.swap_prob > 0 and np.random.rand() < self.swap_prob:
            xl, xr, yl, yr, ml, mr = xr, xl, yr, yl, mr, ml  # nhãn bệnh nhân không đổi
        return {
            "left": xl, "right": xr, "clin": torch.from_numpy(clin),
            "y": torch.from_numpy(y), "y_left": torch.from_numpy(yl), "y_right": torch.from_numpy(yr),
            "m_left": torch.tensor(ml), "m_right": torch.tensor(mr), "pid": int(r["pid"]),
        }
