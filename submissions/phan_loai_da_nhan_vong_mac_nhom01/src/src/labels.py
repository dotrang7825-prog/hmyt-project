"""Nhãn ODIR-5K và ánh xạ từ khoá chẩn đoán (Diagnostic Keywords) sang nhãn từng mắt.

ODIR chỉ cung cấp nhãn 8 lớp ở MỨC BỆNH NHÂN (hợp của hai mắt). Từ khoá chẩn đoán
của từng mắt được dùng để sinh nhãn phụ MỨC MẮT (chỉ dùng làm mục tiêu huấn luyện
phụ, KHÔNG bao giờ dùng làm đầu vào -> không rò rỉ dữ liệu).
"""
import re

CLASSES = ["N", "D", "G", "C", "A", "H", "M", "O"]
CLASS_NAMES = {
    "N": "Normal", "D": "Diabetes (DR)", "G": "Glaucoma", "C": "Cataract",
    "A": "AMD", "H": "Hypertension", "M": "Pathological Myopia", "O": "Other",
}
NUM_CLASSES = len(CLASSES)

# Từ khoá chỉ chất lượng ảnh -> không mang thông tin bệnh, bỏ qua khi tạo nhãn mắt
QUALITY_KEYWORDS = {
    "lens dust", "low image quality", "image offset", "optic disk photographically invisible",
    "no fundus image", "anterior segment image", "image quality",
}
# Ảnh không dùng được (theo ghi chú của ban tổ chức ODIR)
BAD_IMAGE_KEYWORDS = {"no fundus image", "anterior segment image", "optic disk photographically invisible"}

_RULES = [  # (regex, class) – thứ tự quan trọng
    (r"normal fundus", "N"),
    (r"diabetic retinopathy|nonproliferative retinopathy|non proliferative retinopathy", "D"),
    (r"glaucoma", "G"),
    (r"cataract", "C"),
    (r"macular degeneration", "A"),
    (r"hypertensive", "H"),
    (r"patholog\w* myopia|myopi\w* retinopathy|myopic maculopathy|high myopia", "M"),
]


def split_keywords(text):
    if text is None or (isinstance(text, float)):
        return []
    parts = re.split(r"[，,;]", str(text))
    return [p.strip().lower() for p in parts if p.strip()]


def eye_labels_from_keywords(text):
    """Trả về (vector 8 nhãn của một mắt, mask hợp lệ, cờ ảnh hỏng)."""
    kws = split_keywords(text)
    vec = [0] * NUM_CLASSES
    bad = any(k in BAD_IMAGE_KEYWORDS for k in kws)
    disease_kws = [k for k in kws if k not in QUALITY_KEYWORDS]
    for k in disease_kws:
        hit = None
        for pat, c in _RULES:
            if re.search(pat, k):
                hit = c
                break
        if hit is None:
            hit = "O"  # mọi bệnh khác (drusen, epiretinal membrane, ...)
        vec[CLASSES.index(hit)] = 1
    if any(vec[1:]):
        vec[0] = 0  # có bệnh thì không còn "bình thường"
    valid = 1 if (any(vec) and not bad) else 0
    return vec, valid, int(bad)
