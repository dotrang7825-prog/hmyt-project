# Phân loại đa nhãn bệnh lý võng mạc từ cặp ảnh đáy mắt kết hợp dữ liệu lâm sàng

* **\*\*Đề tài:\*\* 2.8 `phan\_loai\_da\_nhan\_vong\_mac` – Phân loại đa nhãn bệnh lý võng mạc từ ảnh đáy mắtNhóm:** nhom01 (20233786, 20233814) – lớp 176336, Học máy trong Y tế
* **Bài báo nền tảng:** DCNet – He et al., *Biomed. Signal Process. Control* 63:102167, 2021 (doi:10.1016/j.bspc.2020.102167)
* **Mô hình chính (A2):** ConvNeXt-Tiny dùng chung cho 2 mắt + Transformer hai mắt + FiLM (tuổi, giới) + đầu phụ từng mắt, BCE; 30,0 triệu tham số
* **Kết quả nổi bật (điểm ODIR = (Kappa + F1 + AUC)/3, ngưỡng 0,5):**

|Tập|DCNet chạy lại (E2)|Mô hình cuối (A2)|
|-|-|-|
|3-fold CV, 3.492 BN|0,791|**0,829** (95% CI 0,821–0,836)|
|Off-site, 500 BN (test ngoài)|0,800|**0,829**|
|On-site, 1.000 BN (test ngoài)|0,770|**0,803**|

Báo cáo chính thức: `report/176336\_N01\_20233786\_20233814\_report.pdf` · Slide chính thức: `slides/176336\_N01\_20233786\_20233814\_slides.pdf`.
Các bản cũ (báo cáo ver1–3, slide ver1–2 ngày 23/11) đã được thay thế bằng bản này.

## Cấu trúc thư mục

```
report/    báo cáo IEEE (PDF + DOCX)
slides/    slide thuyết trình (PDF)
src/       toàn bộ mã huấn luyện / đánh giá (PyTorch + timm)
  configs/       cấu hình từng thí nghiệm (E2…E7b, A1b, A2, A3, A3b)
  src/           dữ liệu, mô hình, loss, độ đo, vòng huấn luyện
  train.py               huấn luyện 3-fold theo bệnh nhân
  external\_test.py       đánh giá trên off-site / on-site (không huấn luyện lại)
  analysis.py            bootstrap CI, so sánh cặp (p-value), độ tin cậy xác suất, phân tích lỗi
  clinical\_importance.py giấu / xáo trộn tuổi, giới khi suy luận
  gradcam.py             Grad-CAM
  baseline\_clinical.py   E0: hồi quy logistic chỉ dùng tuổi, giới
  make\_report\_tables.py  sinh lại các bảng của báo cáo từ results/
  run\_experiment.sh      chạy trọn 1 thí nghiệm trên Kaggle
results/
  splits\_patient\_3fold\_seed42.csv   file chia tập theo bệnh nhân (pid -> fold)
  runs/<thí nghiệm>/                dự đoán từng fold, log huấn luyện, test ngoài, CI
  tables/                           CSV của Bảng VIII–XII trong báo cáo
```

## Dữ liệu

Bộ OIA-ODIR công khai (5.000 bệnh nhân, 10.000 ảnh), **không có dữ liệu bệnh nhân thật nào trong repo**:

* Nhãn Training: Kaggle `andrewmvd/ocular-disease-recognition-odir5k` (`data.xlsx`)
* Ảnh đầy đủ + off-site, on-site: Kaggle `jeftaadriel/oia-odir-dataset`

Chia tập: 3.500 BN Training, loại 8 BN không có ảnh đáy mắt → 3.492 BN, chia 3 fold bằng phân tầng đa nhãn lặp
(seed 42), mỗi vòng tách 10% TRAIN làm VAL (dừng sớm, chọn ngưỡng). Hai mắt của một người luôn cùng một tập.
Off-site và on-site chỉ dùng ở bước kiểm tra cuối. Mọi thí nghiệm dùng chung `results/splits\_patient\_3fold\_seed42.csv`.

## Cách chạy lại

Môi trường đã dùng: Kaggle Notebook, GPU Tesla T4, Python 3.11, PyTorch 2.x, timm. Mỗi thí nghiệm ≈ 2 giờ.

```bash
pip install -r src/requirements.txt
cd src
# 1) tiền xử lý ảnh (cắt viền đen, đệm vuông, 512 px)
python -m src.preprocess --src "<Training Images>" --dst cache/img512
python -m src.preprocess --src "<oia>/Off-site Test Set/Images" --dst cache/offsite512
python -m src.preprocess --src "<oia>/On-site Test Set/Images"  --dst cache/onsite512
# 2) huấn luyện 3-fold + phân tích + test ngoài cho 1 thí nghiệm
bash run\_experiment.sh a2\_full\_bce "data.annotations=<data.xlsx> data.image\_dir=cache/img512" "<oia>"
# 3) E0 (CPU)
python baseline\_clinical.py --annotations <data.xlsx> --out runs/e0\_clinical\_only
# 4) sinh lại bảng của báo cáo từ kết quả có sẵn
python make\_report\_tables.py --runs ../results/runs --out ../results/tables
```

Kiểm tra nhanh không cần dữ liệu thật: `python tests/smoke\_test.py`.
Checkpoint (.pt, \~120 MB/fold) không đưa vào repo vì vượt 10 MB.

## Truy vết số liệu trong báo cáo

|Bảng trong báo cáo|File|
|-|-|
|VIII – kết quả 3-fold|`results/tables/table\_VIII\_cv.csv` ← `results/runs/\*/summary.json`|
|IX – bỏ từng thành phần (ΔFinal, p)|`results/tables/table\_IX\_paired\_comparisons.csv` ← `fold\*\_test\_pred.csv`, `analysis/external\_\*\_pred.csv`|
|X – giấu tuổi, giới khi suy luận|`results/tables/table\_X\_clinical\_masking.csv` ← `runs/a2\_full\_bce/analysis/clinical\_importance.csv`|
|XI – AUC, F1 từng lớp|`results/tables/table\_XI\_per\_class.csv` ← `fold\*\_test\_pred.csv`|
|XII – test ngoài + 95% CI|`results/tables/table\_XII\_external.csv` ← `analysis/external\_\*\_metrics.json`|

p-value lấy bằng bootstrap cặp theo bệnh nhân (500–1.000 lần lấy mẫu), nên chạy lại có thể lệch ở chữ số thứ ba.

## Danh sách thí nghiệm

|Mã|Mô tả|
|-|-|
|E0|Chỉ tuổi, giới (hồi quy logistic)|
|E2|DCNet tái hiện: ResNet-101 + tương quan dày đặc|
|E3|E2, thay backbone bằng ConvNeXt-Tiny|
|E4|E3, thay mô-đun tương quan bằng Transformer hai mắt|
|E6|E4 + FiLM tuổi/giới + đầu phụ từng mắt + ASL|
|**A2**|**E6 nhưng dùng BCE – mô hình cuối**|
|A3 / A3b|Mô hình đầy đủ dùng DCNet thay Transformer (ASL / BCE)|
|E7b|A2 bỏ tuổi, giới|
|A1b|A2 bỏ đầu phụ từng mắt|

## Tài liệu tham khảo chưa có bản toàn văn

BFENet (Ou et al., 2022, doi:10.1016/j.cmpb.2022.106739) và Fundus-DeepNet (Al-Fahdawi et al., 2024,
doi:10.1016/j.inffus.2023.102059): nhóm chưa có bản PDF toàn văn; thông tin trong báo cáo lấy từ tóm tắt.

