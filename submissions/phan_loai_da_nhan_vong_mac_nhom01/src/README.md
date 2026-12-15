# ODIR-5K: Phân loại đa nhãn bệnh lý võng mạc từ cặp ảnh đáy mắt + dữ liệu lâm sàng (v2)

> **Đọc `HUONG_DAN.md` trước.** File đó giải thích vì sao chọn từng mô hình và từng thông số, trả lời các câu hỏi của giảng viên, kèm kế hoạch thí nghiệm và các bước chạy trên Kaggle.

## Chạy nhanh
```bash
pip install -r requirements.txt
python tests/smoke_test.py                                   # kiểm tra mọi tổ hợp mô hình
python -m src.preprocess --src "<Training Images>" --dst cache/img512 --size 512
python viz_data.py --annotations <data.xlsx> --raw_dir "<Training Images>" --out figs
bash run_experiment.sh e6_proposed_full "data.annotations=<data.xlsx> data.image_dir=cache/img512" "<thư mục OIA-ODIR>"
python summarize.py --runs runs
```

## Cấu trúc
```
HUONG_DAN.md            hướng dẫn đầy đủ (lý do chọn mô hình/thông số, câu hỏi giảng viên, Kaggle)
train.py                huấn luyện + đánh giá 3-fold CV (eval.val_only=true: chỉ VAL, dùng khi dò thông số)
run_experiment.sh       1 thí nghiệm trọn gói: train → analysis → clinical_importance → gradcam → zip
run_all.sh              mọi thí nghiệm (máy riêng)
sweep.py                dò siêu tham số trên VAL fold 0
analysis.py             95% CI bootstrap, so sánh cặp (p-value), Brier/ECE, phân tích lỗi, AUC mức mắt
clinical_importance.py  giấu/xáo tuổi, giới lúc suy luận -> mô hình dựa vào lâm sàng bao nhiêu
gradcam.py              Grad-CAM hai mắt; --auto chọn ca TP/FN/FP cho từng bệnh
summarize.py            bảng kết quả (in đậm tốt nhất, có số liệu công bố của DCNet) -> MD/CSV/LaTeX
viz_data.py             hình dữ liệu: phân bố nhãn, tuổi, tiền xử lý trước/sau, ca đặc biệt, tăng cường
external_test.py        test ngoài OIA-ODIR off-site (500 BN) + on-site (1.000 BN), không huấn luyện lại
baseline_clinical.py    E0: chỉ tuổi + giới (hồi quy logistic)
predict.py              suy luận 1 bệnh nhân (kèm xác suất từng mắt)
configs/                base + E1–E7 (thêm dần) + A1–A4 (bỏ một thành phần)
src/                    labels, annotations, preprocess, dataset, models, losses, metrics, engine, utils
tests/smoke_test.py
```

## Các thí nghiệm
| Mã | Nội dung | So với |
|---|---|---|
| E0 | Chỉ tuổi + giới | – |
| E1 | ResNet-50 + cộng đặc trưng hai mắt (Li 2021) | – |
| **E2** | **DCNet ResNet-101 – bài gốc (He 2021)** | số liệu công bố |
| E3 / E3b | ConvNeXt-T / EfficientNet-B3 + DCNet | E2 (backbone) |
| E4 | ConvNeXt-T + Transformer hai mắt | E3 (khối hai mắt) |
| E5 / E5b | + lâm sàng: ghép muộn / FiLM | E4 |
| **E6** | **Đầy đủ: + nhãn phụ mức mắt + ASL + ngưỡng theo lớp** | E5b |
| E7 | E6 bỏ lâm sàng | E6 |
| A1 / A2 / A3 / A4 | E6 bỏ nhãn phụ / ASL→BCE / xattn→DCNet / đóng băng backbone | E6 |
