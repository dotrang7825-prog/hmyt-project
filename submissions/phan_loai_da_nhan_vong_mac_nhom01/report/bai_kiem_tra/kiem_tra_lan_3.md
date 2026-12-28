# Bài kiểm tra lần 3 — Tổng hợp dự án & Quản lý dữ liệu nghiên cứu (RDM)

- **Đề tài:** 2.8 — Phân loại đa nhãn bệnh lý võng mạc từ cặp ảnh đáy mắt kết hợp dữ liệu lâm sàng (`OIA-ODIR` / `ODIR-5K`)
- **Mã thư mục:** `submissions/phan_loai_da_nhan_vong_mac_nhom01`
- **Học phần:** ET4248 – Học máy trong Y tế (Mã lớp: `176336`) | **Nhóm:** `nhom01`
- **Thành viên (ẩn danh bằng MSSV):** `20233786`, `20233814`
- **Kho mã nguồn:** `https://github.com/dotrang7825-prog/hmyt-project`
- **Nhánh & PR nghiệm thu:** `submit/phan_loai_da_nhan_vong_mac-nhom01` (PR #40)
- **Tài liệu nộp cuối:** `report/176336_N01_20233786_20233814_report_ver2.pdf` & `slides/176336_N01_20233786_20233814_slides_ver2.pdf`

---

## Phần 0. Nối kết KT1, KT2 và đính chính lịch sử

1. **Chuyển đổi phạm vi & mã đề tài:**
   - Hồ sơ KT2 (`report/kiem_tra_lan_2.md`) được khôi phục nguyên trạng từ nhánh `gd5-proposed-model` (commit `98c3af64f32389d05518242daf5308f05f2c4f29`, thư mục cũ `submissions/edge_ai_da_benh_ly_nhom01/report/kiem_tra_lan_2.md`) để bảo toàn lịch sử.
   - Đề tài hiện tại là `2.8` (`topic_slug = phan_loai_da_nhan_vong_mac`) trong `submission.json`. Các định hướng **Edge AI / INT8 quantization / Federated Learning** nêu ở KT2 không nằm trong phạm vi thực nghiệm cuối cùng mà chỉ giữ vai trò tham khảo liên quan / hướng phát triển.
2. **Đính chính các lỗi tồn đọng trong `report/kiem_tra_lan_2.md` (không sửa ngược commit lịch sử):**
   - **Bài báo lạc đề #10 trong Bảng A2:** `10.48550/arXiv.2306.12456` (*Automated CPU Design with AI*, RISC-V) không liên quan nhãn khoa/y sinh — **chính thức loại bỏ** khỏi danh mục tham khảo hợp lệ.
   - **Trùng lặp bài báo #2 và #3:** cùng công trình Rodríguez et al. (bản arXiv 2022 `10.48550/arXiv.2207.02335` và bản IEEE JBHI 2023) nhưng từng ghi hai mức điểm khác nhau (`0,900` và `0,824`) — chỉ tham chiếu bản chính thức khi đối sánh.
   - **Dẫn chứng không tồn tại trên repo hiện tại:** các dòng nhắc *"W&B Dashboard (Run: efficientnet_baseline)"*, *"checkpoints/best_model.pth"*, *"evaluate.py"* và *"n = 1,117 ảnh, 60 batches"* thuộc giai đoạn thử nghiệm cũ, không áp dụng cho mã nguồn nộp cuối (`src/train.py`, log CSV cục bộ, 3.492 bệnh nhân CV + 1.500 bệnh nhân ngoài).
   - **Chuẩn hóa trích dẫn KT2:** rà lại định dạng Markdown/bảng (Bảng B1, C3) và lưu ý năm xuất bản bài `10.3390/app132111620` (vol. 13, năm 2023).
3. **Cập nhật ẩn danh & hồ sơ cuối:**
   - Gỡ họ tên thật ở bảng bìa `T1` trong `report_ver2.docx` (quét toàn bộ XML document/header/footer xác nhận sạch tên thật và email).
   - Bổ sung `repo_link_optional` trong `submission.json`, `assert va ∩ te` trên `pid` tại `src/train.py:68`, **`Hình 7`** (`results/runs/a2_full_bce/analysis/learning_curve_a2.png`), 2 dòng **`A2 (1-fold)`** và đoạn phân tích mới tại **`BẢNG XII`**, cùng mục **`X. ĐÓNG GÓP TÁC GIẢ`** theo MSSV.
4. **Khai báo sử dụng AI:** nhóm sử dụng công cụ AI để hỗ trợ rà soát mã nguồn, kiểm tra tính nhất quán số liệu và chuẩn hóa văn bản; toàn bộ kết quả thực nghiệm do nhóm chạy và chịu trách nhiệm (chi tiết tại mục `IX. TUYÊN BỐ SỬ DỤNG AI` trong `report_ver2.docx`).

---

## Phần A. Pipeline end-to-end (E2E) và khả năng tái lập

### A.1. Luồng xử lý gắn bằng chứng `file:dòng`
| Giai đoạn | Thành phần & cấu hình (`a2_full_bce`) | Bằng chứng mã nguồn / artifact | Ghi chú minh bạch |
|---|---|---|---|
| **1. Tiền xử lý ảnh** | Cắt viền đen và resize về `512` (cache JPEG q=95), nạp và resize về `448×448` (`INTER_LINEAR`), `mirror_right=true` | `src/preprocess.py`, `results/runs/a2_full_bce/config.json` | Ảnh qua 2 lần resize; **không bật CLAHE** (`--clahe` chỉ là cờ CLI tùy chọn, không có trong `config.json` hay `report_ver2.docx`). |
| **2. Lọc ảnh hỏng & chia fold** | `n_folds=3`, `val_frac=0.1`, `seed=42`, `drop_bad_images=true` (3.500 → 3.492 bệnh nhân: Fold 0=`1.169`, Fold 1=`1.154`, Fold 2=`1.169`) | `src/src/engine.py:29-39`, `src/train.py:63-68` | Đã khép kín 3 `assert` không rò rỉ `pid`: `tr∩va`, `tr∩te` (`src/train.py:66-67`) và `va∩te` (`src/train.py:68`). Khi tái sử dụng `runs/splits.csv`, code chưa tự kiểm tra thay đổi của `seed`/`n_folds`/`drop_bad_images`. |
| **3. Mô hình & hợp nhất** | `convnext_tiny.fb_in1k` + `xattn` (2 lớp, dim `256`) + FiLM lâm sàng (tuổi, giới; `clin_dropout=0.1`) + đầu phụ từng mắt (`aux_eye=true`, `aux_weight=0.3`), `swap_prob=0.5` | `results/runs/a2_full_bce/config.json`, `src/src/losses.py:7,22` | Trong tập thí nghiệm có cả `AsymmetricLoss` và `FocalLoss`; cấu hình chốt `a2_full_bce` dùng `loss=bce` (`pos_weight=false`). |
| **4. Huấn luyện & Regularization** | `epochs=30`, `patience=6`, `batch_size=16`, `lr_backbone=1e-4`, `lr_head=1e-3`, `weight_decay=0.05`, `warmup_epochs=1`, `dropout=0.3`, `drop_path=0.1`, `amp=true`, `clip_grad=5.0` | `src/train.py:38`, `src/sweep.py:24`, `src/train.py:123` | **Early stopping theo `val_final`**, chưa ghi `val_loss`. Chi tiết (`fold*_log.csv`): F0 `23 ep` (best `16`, loss `0.4902→0.0649`, `val_final=0.8693`); F1 `26 ep` (best `19`, loss `0.4855→0.0507`, `val_final=0.8484`); F2 `23 ep` (best `16`, loss `0.4973→0.0759`, `val_final=0.8299`). Hình: `analysis/learning_curve_a2.png` (`Hình 7`). |
| **5. Ngưỡng & hiệu chuẩn** | Ngưỡng cố định `0.50` vs `tune_thresholds` (lưới `0.05–0.95`, 37 điểm); tính `brier` và `ece` (`n_bins=10`) | `src/src/metrics.py:50-62`, `src/src/metrics.py:65-80`, `src/analysis.py:96-106` | `tune_thresholds` dùng `if s > best:` nên ưu tiên ngưỡng nhỏ nhất khi hòa F1, gây dao động mạnh (`th_N`: `0.05`→`0.875`) và làm `odirTh_final` tụt `-0.0116` (`0.8288→0.8171`). Ngoài ra `metrics.py:65-80` tính ECE **macro 8 lớp**, còn `reliability_plot` trong `analysis.py:96-106` flatten `N×8`; chưa tính Calibration Intercept/Slope. |
| **6. Kiểm thử ngoài & giải thích** | Đánh giá `off-site` (`n=500`) và `on-site` (`n=1.000`); giữ nguyên đủ 500/1.000 bệnh nhân theo chuẩn benchmark; Grad-CAM + phân tích lỗi TP/FP/FN | `src/external_test.py:58,74-82`, `src/analysis.py:5`, `results/runs/a2_full_bce/analysis/external_summary.json` | `external_test.py` không lưu cột `th_*` (luôn dùng `0.50`). Lưu ý: cột `macro_f1` trong `BẢNG VIII` của báo cáo giữ số `summary.json` (`th=val`, ví dụ `A2 = 0,641`, `A3/A3b = 0,642`) để so nội bộ cùng hệ quy chiếu; khi chuẩn hóa về `th=0,50` để đối chiếu tập ngoài, `macro_f1` của `A2` là `0,6288`. |

### A.2. Tổng hợp kết quả chuẩn hóa cùng ngưỡng `0,50` (`a2_full_bce`)
| Tập đánh giá | Cách suy luận | `n` | `odir_kappa` | `odir_f1` | `odir_auc` | `odir_final` | `macro_auc` | `macro_f1` | `mAP` | `brier` | `ece` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CV (3-fold mean)** | 1 fold | 3.492 | 0,6458 | 0,9132 | 0,9273 | **0,8288** | 0,8938 | **0,6288** | 0,6771 | 0,0731 | 0,0614 |
| **Off-site** | Single-fold mean | 500 | – | – | – | **0,8026** | – | – | – | – | 0,0753 |
| **Off-site** | Ensemble 3 fold | 500 | 0,6448 | 0,9143 | 0,9269 | **0,8287** | 0,8959 | **0,6303** | 0,6609 | 0,0699 | 0,0518 |
| **On-site** | Single-fold mean | 1.000 | – | – | – | **0,7858** | – | – | – | – | 0,0805 |
| **On-site** | Ensemble 3 fold | 1.000 | 0,5903 | 0,9018 | 0,9171 | **0,8031** | 0,8837 | **0,5565** | 0,6122 | 0,0776 | 0,0556 |

- **F1 từng lớp trên CV tại ngưỡng `0,50` (mean 3 fold / OOF gộp, đối chiếu `th=val`):** `N`: `0,7010` / `0,7007` (vs `0,7004`); `D`: `0,7564` / `0,7565` (vs `0,7583`); `G`: `0,6058` / `0,6059` (vs `0,5877`); `C`: `0,8454` / `0,8424` (vs `0,8283`); `A`: `0,5542` / `0,5575` (vs `0,5918`); **`H`: `0,0428` / `0,0472` (vs `0,1514`, khớp xu hướng `0,0000` trên off-site/on-site)**; `M`: `0,8873` / `0,8869` (vs `0,8739`); `O`: `0,6379` / `0,6380` (vs `0,6352`).
- **Tái lập (Reproducibility):** cố định `seed=42`, cấu hình lưu trong `src/configs/*.yaml` và `results/runs/*/config.json`, chia fold lưu trong `runs/splits.csv` (khi chạy), file dự đoán từng fold (`fold*_test_pred.csv`), bảng chuẩn hóa (`analysis/cv_th05_summary.csv`) và kết quả ngoài (`external_summary.json`) đã lưu trong repo. **Giới hạn tái lập:** `delete_ckpt=true` (không commit trọng số lớn), notebook `src/odir_mlclin_kaggle.ipynb` chạy trên Kaggle và commit ở trạng thái sạch (`6/6` code cell chưa kèm output) cùng đường dẫn ví dụ `/kaggle/input/...` (`src/external_test.py:13`); cần mount bộ ODIR-5K theo `docs/datasheet.md` để huấn luyện lại từ ảnh gốc.

---

## Phần B. Kết quả rà soát tự động (`review_project.py`) và kiểm tra nội bộ

| Check ID | Trạng thái ban đầu | Phân loại | Bằng chứng & hướng xử lý / giải trình |
|---|---|---|---|
| `M1.LIT_MATRIX` | `FAIL` | **Dương tính giả (lỗi parser)** | Tool quét trúng bản `report.docx` v1 cũ hoặc không bắt regex bảng DOCX. Bản chính thức `report_ver2.docx` **đã có** `BẢNG IIa` (`T4`: 10 bài so sánh y văn gồm Tác giả/Năm, Dataset, Kiến trúc, F1/AUC, XAI, Hạn chế). |
| `I.CITATION_INTEGRITY` | `FAIL` | **Lỗi regex/DataCite + 1 bài lạc đề KT2** | (1) `10.1016/S2214-109X` bị regex cắt cụt trước dấu `(` trong `references.bib`. (2) Các DOI arXiv (`10.48550/arXiv.1706.03762`, `10.48550/arXiv.1706.04599` trong `.bib`; `2207.02335`, `2210.04620`, `2411.00869` trong KT2) đăng ký qua **DataCite** nên tra Crossref báo không thấy. (3) Riêng `10.48550/arXiv.2306.12456` trong `kiem_tra_lan_2.md` là bài lạc đề đã được đính chính loại bỏ ở Phần 0. |
| `S.MANIFEST` | `WARN` | Giải trình | `topic_slug = phan_loai_da_nhan_vong_mac` (mã `2.8`) chưa có file riêng trong `rubric/topics/`; áp dụng tiêu chí chung của nhóm đề tài ảnh y tế. |
| `M3.REGULARIZATION` | `WARN` | **Đã bổ sung hình** | Code có `dropout`, `drop_path`, `weight_decay=0.05`, `warmup`, `patience=6` (`src/train.py:38`, `src/sweep.py:24`). Đã chèn **`Hình 7`** (`learning_curve_a2.png`) vào `report_ver2.docx` và ghi rõ dừng sớm theo `val_final` (chưa log `val_loss`). |
| `M3.TRACKING` | `WARN` | Tồn đọng chấp nhận được | Chưa có link W&B/TensorBoard công khai; lịch sử huấn luyện lưu cục bộ dạng CSV (`src/train.py:123`: `fold0..2_log.csv`). |
| `M4.XAI`, `M4.ERROR_ANALYSIS`, `F.PAPER_STRUCTURE` | `WARN` | **Quét nhầm v1** | Tool trích dẫn `report.docx` (v1). Trên `report_ver2.docx` đã có đủ `Hình 5. Grad-CAM`, phân tích `TP/FP/FN` (`confusion_per_class.csv`), `VII. Hạn chế và hướng phát triển`, `VIII. Kết luận`, `IX. TUYÊN BỐ SỬ DỤNG AI`, `X. ĐÓNG GÓP TÁC GIẢ` và `Tài liệu tham khảo`. |
| `F.CREDIT` | `WARN` | **Đã bổ sung** | Đã thêm mục **`X. ĐÓNG GÓP TÁC GIẢ`** theo MSSV `20233786`, `20233814` vào `report_ver2.docx`. |
| `F.ABS_PATH`, `F.NOTEBOOK_EXEC` | `WARN` | Giải trình môi trường Kaggle | `src/external_test.py:13` chỉ là ví dụ docstring; `src/odir_mlclin_kaggle.ipynb` chạy trên Kaggle GPU nên dùng `/kaggle/input`–`/kaggle/working` và lưu bản sạch không output (`6/6` cell). |
| `M1.GIT`, `M2.PR`, `M3.PROPOSED`, `M4.XAI_CASES`, `I.CONTRIBUTION`, `F.QA` | `MANUAL` | Tự kiểm | Đã điền `repo_link_optional` trong `submission.json`; rà mô tả PR #40 theo `.github/PULL_REQUEST_TEMPLATE.md`; giữ bằng chứng commit và kiểm đóng góp thành viên trước buổi bảo vệ. |

**Đối chiếu sau khi cập nhật (`review_final_after.json`):** nhóm đã chạy lại cả `scripts/validate_submission.py` và `scripts/review_project.py` trước khi đẩy commit cuối.

---

## Phần C. Quản lý dự án

- **Cơ chế nhánh & nghiệm thu:** nộp trên nhánh `submit/phan_loai_da_nhan_vong_mac-nhom01` thông qua **PR #40** (PR #8 cũ đã đóng). Không tạo PR mới khi cập nhật KT3.
- **Quy ước commit:** 6/7 commit trước đợt KT3 tuân thủ chuẩn `<type>(<scope>): <subject>`; commit KT3 tiếp tục giữ đúng chuẩn này (`docs(nhom01): ...`).
- **Phân công theo MSSV (ẩn danh, khớp bảng `X. ĐÓNG GÓP TÁC GIẢ` trong `report_ver2.docx`):**
  - `20233786`: Lên ý tưởng, Quản lý dữ liệu, Phát triển phần mềm, Thực nghiệm và khảo sát, Viết bản thảo gốc, Trực quan hóa kết quả.
  - `20233814`: Phương pháp nghiên cứu, Quản lý dữ liệu, Phát triển phần mềm, Kiểm định, Phân tích định lượng, Rà soát và chỉnh sửa bản thảo.
- **Ghi chú Zero Freerider (`I.CONTRIBUTION`):** repo nộp bài gom commit qua tài khoản đẩy (`dotrang7825-prog`); đối chiếu phân công thực tế qua lịch sử làm việc, bảng CRediT và phiếu đánh giá đồng đẳng khi bảo vệ.
- **Quản lý rủi ro kỹ thuật đã ghi nhận:** (i) mất cân bằng lớp nghiêm trọng ở lớp `H` (`103/3.492` ca CV, `f1_H = 0,0428` ở `th=0,50` và `0,0000` trên test ngoài); (ii) dịch chuyển phân bố `CV → On-site` (`-0,0430` ở mô hình đơn); (iii) GPU giới hạn phải chạy Kaggle và không commit checkpoint nặng (`delete_ckpt=true`).

---

## Phần D. Quản lý dữ liệu nghiên cứu (RDM)

### D.1. Vòng đời dữ liệu nghiên cứu 7 giai đoạn
| Giai đoạn | Thực hiện trong dự án | Bằng chứng |
|---|---|---|
| **1. Lập kế hoạch (Plan)** | Xác định bài toán phân loại đa nhãn 8 lớp (`N, D, G, C, A, H, M, O`) theo bệnh nhân; quy định không lưu dữ liệu thô trên GitHub và ẩn danh MSSV. | `submission.json`, `docs/datasheet.md` |
| **2. Thu thập (Collect)** | Tải bộ dữ liệu công khai `ODIR-5K` (`3.500` BN huấn luyện, nguồn Kaggle) và `OIA-ODIR` (`500` off-site, `1.000` on-site). | `results/runs/a2_full_bce/config.json`, `docs/datasheet.md` |
| **3. Xử lý & QA (Process)** | Lọc 8 BN ảnh hỏng khi huấn luyện CV (`3.500 → 3.492`), cắt viền đen & resize (`512` → `448`), lật gương mắt phải (`mirror_right=true`), chuẩn hóa tuổi/giới theo thống kê tập `tr` (không rò rỉ sang `va`/`te`). | `src/preprocess.py`, `src/src/engine.py:29-39`, `src/train.py:68` |
| **4. Phân tích (Analyze)** | Huấn luyện 3-fold CV theo `pid`, ablation 16 cấu hình YAML, kiểm định bootstrap, đánh giá ngoại vi (`off-site`, `on-site`), Grad-CAM và phân tích lỗi TP/FP/FN. | `src/configs/*.yaml`, `results/runs/a2_full_bce/analysis/*` |
| **5. Bảo quản (Preserve)** | Loại trừ `data.xlsx`/ảnh gốc và checkpoint nặng khỏi Git (`delete_ckpt=true`); lưu giữ mã nguồn, cấu hình JSON/YAML, `fold*_log.csv`, `fold*_test_pred.csv`, `cv_th05_summary.csv`, `external_summary.json` và `learning_curve_a2.png`. | `results/runs/a2_full_bce/`, `.gitignore` |
| **6. Chia sẻ (Share)** | Công bố mã nguồn, báo cáo PDF `ver2`, slides `ver2` và hồ sơ kiểm tra qua kho GitHub / PR #40; tôn trọng giấy phép dữ liệu gốc (chỉ dẫn link, không tái phân phối ảnh bệnh nhân). | `https://github.com/dotrang7825-prog/hmyt-project` |
| **7. Tái sử dụng (Reuse)** | Kèm `docs/datasheet.md`, `references.bib` và hướng dẫn lệnh trong `README.md` để nhóm sau tái lập hoặc mở rộng. | `docs/datasheet.md`, `README.md` |

### D.2. Kế hoạch quản lý dữ liệu rút gọn (DMP — Mini)
- **Loại & dung lượng dữ liệu:** (i) thô: cặp ảnh đáy mắt trái/phải + bảng `data.xlsx` (tuổi, giới, từ khóa chẩn đoán, 8 nhãn nhị phân); (ii) dẫn xuất: cache ảnh `512px`, `splits.csv`, log CSV, dự đoán CSV/JSON, biểu đồ PNG và báo cáo DOCX/PDF/MD.
- **Định dạng & quy ước đặt tên:** CSV/JSON/YAML/Markdown/BibTeX (UTF-8), mã hóa `<ten_thi_nghiem>/fold<k>_*.{csv,json}`; tài liệu nộp theo `176336_N01_20233786_20233814_<loai>_ver2.<ext>`.
- **Đạo đức & bảo mật:** dữ liệu ODIR-5K/OIA-ODIR công khai đã ẩn danh bệnh nhân; không tải ảnh gốc lên kho Git; ẩn danh danh tính sinh viên trong hồ sơ nộp bằng MSSV.
- **Lưu trữ & sao lưu:** dữ liệu thô lưu trên Kaggle Input / máy cục bộ; mã nguồn và kết quả tổng hợp đồng bộ qua Git/GitHub (`submit/phan_loai_da_nhan_vong_mac-nhom01`). **Hạn chế cần bổ sung sau:** ghi rõ SHA-256 checksum và phiên bản cụ thể của gói tải `data.xlsx` trong `docs/datasheet.md` nếu chưa có.

### D.3. Protocol – CRF (ánh xạ trường dữ liệu nghiên cứu)
- **Đơn vị quan sát (Protocol):** 1 bệnh nhân (`pid`) gồm cặp 2 ảnh đáy mắt đồng thời (mắt trái `L`, mắt phải `R`) và biến lâm sàng nền. Không tách hai mắt của cùng 1 bệnh nhân sang hai tập train/val/test khác nhau (`src/train.py:66-68`).
- **Tiêu chí chọn/loại:** *CV nội bộ* chọn `3.500` BN ODIR-5K và loại `8` BN ảnh lỗi (`drop_bad_images=true` → `3.492` BN); *kiểm thử ngoài* giữ nguyên `500` BN off-site và `1.000` BN on-site để đối sánh chuẩn công bố.
- **Biểu mẫu thu thập biến (CRF mapping):**
  - *Định danh giả:* `pid` (khóa chính).
  - *Nhân khẩu học:* `Patient Age` (liên tục, chuẩn hóa bằng thống kê tập `tr`), `Patient Sex` (nhị phân).
  - *Đầu vào hình ảnh:* `Left-Fundus` và `Right-Fundus` (lật gương khi `mirror_right=true`).
  - *Nhãn đầu ra (8 biến nhị phân đa nhãn):* `N` (Normal), `D` (DR), `G` (Glaucoma), `C` (Cataract), `A` (AMD), `H` (Hypertension), `M` (Pathological Myopia), `O` (Other).
  - *Biến dẫn xuất đánh giá:* `p_N..p_O`, `pL_*`, `pR_*`, `th_*` (chỉ có trên CV khi bật `tune_thresholds`, đánh giá chính thức dùng `0.50`) và `fold`.

---

## Phần E. Tự thẩm định theo FAIR, TRIPOD+AI và PROBAST+AI

### E.1. Khung FAIR
| Nguyên tắc | Mức đáp ứng | Bằng chứng / Ghi chú |
|---|---|---|
| **F — Findable** | Khá | Cấu trúc thư mục chuẩn `submissions/phan_loai_da_nhan_vong_mac_nhom01/`, `submission.json` (đã có `repo_link_optional`), `references.bib` có DOI. Chưa có Zenodo DOI cho release mã nguồn. |
| **A — Accessible** | Khá | Truy cập công khai qua GitHub; ảnh gốc tải từ Kaggle hợp pháp thay vì commit trực tiếp lên repo. |
| **I — Interoperable** | Tốt | Định dạng mở chuẩn (CSV, JSON, YAML, Markdown, BibTeX, `.ipynb`); hàm đánh giá `odir_kappa/f1/auc/final` công khai tại `src/src/metrics.py`. |
| **R — Reusable** | Khá | Có `config.json`, `seed=42`, `docs/datasheet.md` và mã nguồn chia module. Điểm trừ: thiếu checkpoint (`delete_ckpt=true`), notebook chưa kèm output chạy và chưa kiểm tra hash của `splits.csv`. |

### E.2. Checklist rút gọn TRIPOD+AI
| Nhóm mục | Trạng thái | Bằng chứng / Ghi chú |
|---|---|---|
| **Tiêu đề, mục tiêu & đối tượng sử dụng** | Đạt | Nêu rõ bài toán phân loại đa nhãn 8 bệnh lý võng mạc phục vụ sàng lọc hỗ trợ (chưa thay thế chẩn đoán lâm sàng) trong `report_ver2.docx`. |
| **Nguồn dữ liệu & tiêu chí loại trừ** | Đạt | Nêu rõ ODIR-5K (`3.500` → `3.492` sau lọc 8 ca ảnh hỏng) và kiểm thử ngoài off-site (`500`) / on-site (`1.000`). |
| **Xử lý đầu ra, dự đoán & leakage** | Đạt | Báo cáo đồng bộ ở ngưỡng `0,50` (ghi chú riêng `BẢNG VIII`); 3 `assert` trên `pid` (`src/train.py:66-68`); chuẩn hóa tuổi/giới chỉ fit trên `tr`. |
| **Đo lường hiệu năng & hiệu chuẩn** | Một phần | Có `odir_final`, `macro_auc`, `macro_f1`, `mAP`, `brier`, `ece`, reliability diagram và bootstrap CI. **Chưa có:** Calibration Intercept & Slope; lệch định nghĩa ECE giữa `metrics.py:65-80` (macro 8 lớp) và `analysis.py:96-106` (flatten `N×8`). |
| **Phân tích lỗi, XAI & đóng góp lâm sàng** | Đạt (cơ bản) | Có `confusion_per_class.csv`, `Hình 5. Grad-CAM`, `Hình 7` (learning curve) và thử nghiệm tầm quan trọng tuổi–giới (`clinical_importance.py`). Chưa thẩm định XAI mù bởi bác sĩ nhãn khoa. |
| **Giới hạn, công bằng & minh bạch AI** | Đạt | Nêu rõ *domain shift* (`-0,0262` off-site, `-0,0430` on-site ở mô hình đơn), thất bại lớp hiếm `H` ở ngưỡng `0,50`, mục `IX. TUYÊN BỐ SỬ DỤNG AI` và mục `X. ĐÓNG GÓP TÁC GIẢ`. |

### E.3. Tự đánh giá nguy cơ thiên lệch PROBAST+AI
| Miền đánh giá | Mức nguy cơ | Lý giải trung thực |
|---|---|---|
| **1. Đối tượng tham gia (Participants)** | **Trung bình** | Dữ liệu công khai đa cơ sở từ Trung Quốc (ODIR-5K/OIA-ODIR), thiếu metadata phân tầng theo thiết bị chụp/chủng tộc để kiểm chứng công bằng ngoài nhóm. |
| **2. Biến dự đoán (Predictors)** | **Thấp–Trung bình** | Chỉ dùng cặp ảnh đáy mắt và tuổi/giới (sẵn có khi sàng lọc, không rò rỉ nhãn); chuẩn hóa fit riêng trên `tr`. Rủi ro nhẹ: chưa bật `CLAHE`/chuẩn hóa miền máy chụp. |
| **3. Kết quả đầu ra (Outcome)** | **Trung bình** | Nhãn đa lớp gán theo quy ước ODIR; lớp `O` gộp tạp nhiều bệnh, lớp `H` có ít mẫu dương (`103` ca CV) dễ bị sót hoặc chồng lấp dấu hiệu với `D`. |
| **4. Phân tích (Analysis)** | **Thấp–Trung bình** | Tách hoàn toàn theo `pid`, báo cáo trung thực `single-fold` vs `ensemble` và chuẩn hóa ngưỡng `0,50`. Rủi ro còn lại: (i) `early stopping` theo `val_final` trên Val nhỏ (~10% train) thay vì `val_loss`; (ii) `tune_thresholds` bị quá khớp khi bật; (iii) mẫu dương lớp `H` nhỏ (16 off-site, 30 on-site) khiến F1 dao động mạnh. |
| **Kết luận chung PROBAST+AI** | **Trung bình (Moderate risk)** | Phù hợp nghiên cứu học thuật/PoC; cần hiệu chuẩn lại, mở rộng dữ liệu đa sắc tộc/đa máy chụp và thẩm định tiền cứu trước mọi ứng dụng lâm sàng thực tế. |

### C2. Kỷ luật Git
| Nhánh | Có? | SHA cuối |
|---|---|---|
| `submit/phan_loai_da_nhan_vong_mac-nhom01` | Có | `5dcc788b0d9975b17a1ec4ed79238ff1ea5d0b5d` |
| `gd1`–`gd7` | Không có nhánh riêng | Đối chiếu `origin/gd5-proposed-model` |

- Commit đúng quy ước: 17/27 (63,0%) — lệnh đếm: `git log --format="%s"`
- Commit theo thành viên (alias / hệ thống): `alias_1` (14), `fossbk-spec` (8), `Claude` (3), `admin` (3), `alias_2` (1) — nguồn: `git shortlog -sn --all` (đã ẩn danh tên thật)
- Đối chiếu `kiem_tra_lan_2.md` (`1b6c9d6` vs `HEAD`): không có khác biệt (diff rỗng)
- Checksum `data.xlsx` (268.198 B): `0507270F4EDAD478857A300514018EABEFFF5FE3CE04ED3B5BD4FCEFBD5F54BF` (nguồn cục bộ, đối chiếu D2/D4)
### B3. Review nội bộ qua PR (ghi nhận thực tế)
- Không mở đủ 2 PR nội bộ giữa các nhánh `gd` trên fork; quá trình rà soát/nghiệm thu tập trung tại PR #40 trên nhánh `submit/phan_loai_da_nhan_vong_mac-nhom01` (PR #8 đã đóng).
- Bổ sung 95% CI: chưa xuất đầy đủ cho mọi dòng tổng hợp trong log/CSV hiện tại (đối chiếu mục A.2 và E.1).
- Nguồn gốc KT1 (19/10/2026): https://docs.google.com/document/d/1u8px8-notUU0kHwxbZudq6IVh1t4oRSx/edit?rtpof=true
---

## Phần F. Khai báo sử dụng AI

- **Phạm vi sử dụng công cụ AI:** Hỗ trợ rà soát mã nguồn, kiểm tra tính nhất quán số liệu, chuẩn hóa cấu trúc văn bản Markdown/bảng biểu và rà soát định dạng hồ sơ nộp bài.
- **Phần do nhóm tự thực hiện:** Thiết kế/chạy toàn bộ thực nghiệm trên dữ liệu `ODIR-5K` / `OIA-ODIR`, thu thập log/kết quả, kiểm chứng đối chiếu số liệu từ file kết quả gốc và kiểm duyệt nội dung cuối cùng.
- **Cam kết trách nhiệm & ẩn danh:** Hai thành viên (`20233786`, `20233814`) chịu trách nhiệm hoàn toàn về tính chính xác, khả năng tái lập và liêm chính học thuật của báo cáo (chi tiết đầy đủ tại mục `IX. TUYÊN BỐ SỬ DỤNG AI` trong `report_ver2.docx`).
- **Tuyên bố về liêm chính lịch sử:** Không sửa ngược nội dung `kiem_tra_lan_2.md` (chuyển bằng `git mv`, đối chiếu `1b6c9d6` -> `HEAD` diff rỗng); mọi đính chính thực hiện ở `Phần 0` của file này và không force-push xóa commit đã nộp.
