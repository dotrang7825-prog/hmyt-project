# HƯỚNG DẪN ĐỀ TÀI
## Phân loại đa nhãn bệnh lý võng mạc từ cặp ảnh đáy mắt kết hợp dữ liệu lâm sàng
Môn Học máy trong y tế — Nhóm 01 — Bộ dữ liệu ODIR-5K

Tài liệu này dùng cho ba việc:
1. **Chạy code**: Mục 9 và Mục 10.
2. **Trả lời câu hỏi của giảng viên**: Mục 1 và Mục 8.
3. **Giải thích vì sao chọn từng mô hình, từng thông số**: Mục 4 đến Mục 7. Có thể dùng thẳng cho phần Phương pháp của báo cáo và slide.

---

## Mục lục
1. Bài học từ bản trước và đối chiếu với từng nhận xét của giảng viên
2. Đặt vấn đề – mục tiêu (bản viết lại cho thống nhất)
3. Pipeline tổng thể
4. Dữ liệu: chia tập, tiền xử lý, tăng cường – và lý do
5. Chọn bài báo gốc và lý do đề xuất từng cải tiến
6. Vì sao chọn mô hình này (backbone, khối hợp nhất, nhánh lâm sàng, hàm mất mát)
7. Vì sao chọn từng thông số – nguồn gốc và cách kiểm chứng
8. Hai câu hỏi ở slide 15: “chọn trọng số tối ưu thế nào?” và “bỏ phần chiếm nhiều nhất thì sao?”
9. Kế hoạch thí nghiệm và ngân sách GPU
10. Chạy trên Kaggle từng bước
11. Thu kết quả, vẽ bảng, viết slide và báo cáo
12. Lỗi thường gặp

---

## 1. Bài học từ bản trước

### 1.1. Đối chiếu từng nhận xét của giảng viên (23/11) với cách xử lý

| # | Nhận xét | Bản này làm gì | Lấy ở đâu |
|---|---|---|---|
| 1 | Slide 2 phải là **Mục lục** | Thêm slide mục lục | – |
| 2 | Hạn chế hiện nay cần **số liệu cụ thể, có trích dẫn** | Dùng số liệu GBD 2021 [1] và thống kê ODIR do nhóm tự đếm (Mục 2) | `figs/data_stats.csv` |
| 3 | “Vấn đề cần giải quyết” phải **thống nhất với mục tiêu** | Viết lại theo cặp *vấn đề → mục tiêu*, một vấn đề ứng với một mục tiêu (Mục 2) | – |
| 4 | Thêm slide **pipeline** sau đặt vấn đề | Sơ đồ ở Mục 3 | – |
| 5 | Review y văn: **in đậm bài nhóm dựa vào**, review kỹ hơn | **DCNet [9]** là bài gốc, đã tái hiện được (E2). Mỗi bài ghi rõ hạn chế (Mục 5) | – |
| 6 | Dataset: **biểu đồ cột**, có **%**, sắp xếp, **tên tiếng Anh rõ ràng** | `viz_data.py` vẽ sẵn | `figs/fig_label_distribution.png` |
| 7 | Tăng cường dữ liệu phải **đảm bảo cấu trúc sinh lý** khi xoay, lật | Bỏ lật dọc và xoay 90°, chỉ xoay ±15°. Mắt phải được lật ngang **cố định** (Mục 4.4) | `fig_augmentation.png`, `fig_mirror_right.png` |
| 8 | Mọi ảnh xử lý phải có **ảnh gốc** để so sánh trước/sau; nêu **hạn chế của ảnh** | Hình từng bước, ghi kích thước từng bước | `fig_preprocessing.png` |
| 9 | Khi nói vùng võng mạc hữu ích, đưa **ca đặc biệt** (ảnh méo…) | Bộ ảnh bụi ống kính, lệch tâm, chất lượng thấp, không phải đáy mắt | `fig_special_cases.png` |
| 10 | Nêu **lý do chọn model**: nêu hạn chế các bài trước rồi mới đề xuất | Mục 5 (hạn chế → đề xuất) và Mục 6 (lý do từng khối) | – |
| 11 | **Làm sao chọn trọng số tối ưu? Bỏ tham số chiếm phần lớn nhất thì ảnh hưởng gì?** | Mục 8: dừng sớm trên VAL, dò thông số chỉ trên VAL, bỏ từng thành phần, đóng băng backbone, xoá thông tin lâm sàng lúc suy luận | `sweep.py`, configs `a1`–`a4`, `clinical_importance.py` |
| 12 | Kết quả: **in đậm** giá trị tốt nhất của nhóm và của bài khác | `summarize.py` tự in đậm, có dòng số liệu công bố của DCNet | `runs/results.md`, `table*.tex` |
| 13 | Chạy các model khác **trên cùng tập ảnh** để so với nhóm | E1 (Li 2021) và E2 (DCNet) chạy lại trên **cùng cách chia** | configs `e1`, `e2` |
| 14 | Thêm **bài báo gốc** về model nhóm làm | DCNet [9] (cách làm hai mắt), ConvNeXt [14] (backbone), HyMNet [15] (lâm sàng) | – |
| 15 | Kết luận, hạn chế: **viết đơn giản, tự viết, không dùng AI** | Gợi ý cách viết ở Mục 11.3 | – |
| 16 | Hướng phát triển phải **giải quyết các hạn chế** đã nêu | Bảng hạn chế ↔ hướng phát triển ở Mục 11.4 | – |
| 17 | Làm thêm gì thì **cập nhật timeline** | Mẫu timeline ở Mục 11.5 | – |
| 18 | Slide cuối là **tài liệu tham khảo** | – | – |

### 1.2. Các lỗi phương pháp của bản cũ (từ file góp ý)

| Lỗi cũ | Vì sao là lỗi | Bản này |
|---|---|---|
| Không có ablation | Không chứng minh được thành phần nào thật sự giúp | Hai loại ablation: **thêm từng bước** (E1→E7) và **bỏ từng thành phần** khỏi mô hình đầy đủ (A1–A4, E7) |
| Chỉ chép số liệu bài khác | Khác dữ liệu, khác cách chia, khác độ đo, nên không so sánh được | Chạy lại DCNet trên cùng cách chia và báo cáo **cùng độ đo chính thức ODIR**. Lần chạy đầu E2 đạt Final 0,816, bài gốc 0,827 |
| Chỉnh quá nhiều thứ trên một tập VAL nhỏ (epoch, nhiệt độ T, 8 ngưỡng, 8 trọng số ensemble, luật N) | Dễ “học vẹt” tập VAL, kết quả test bị lạc quan | Bỏ ensemble, nhiệt độ và luật N. Chỉ còn dừng sớm và 8 ngưỡng. **Kết quả chính dùng ngưỡng 0,5**, kết quả với ngưỡng tối ưu để ở cột riêng |
| Tập test nhỏ (H chỉ 15 ca), chỉ một tập đánh giá | Một ca sai đã làm F1 thay đổi vài điểm; không biết mô hình có tổng quát không | **3-fold CV** (mỗi BN được test một lần) + **hai tập test ngoài off-site/on-site (1.500 BN)** + **CI 95% bootstrap** + **so sánh cặp có p-value** |
| Không có Grad-CAM và phân tích lỗi | Không biết mô hình nhìn vào đâu, không biết vì sao G có AUC cao mà F1 thấp | `gradcam.py --auto` tự chọn ca đúng, ca bỏ sót, ca báo nhầm cho từng bệnh. `analysis.py` xuất bảng TP/FP/FN |
| Nói “xác suất sát thực tế” nhưng không đo | Không có bằng chứng | Báo cáo **Brier** và **ECE**, kèm biểu đồ reliability |
| Thiếu ảnh nên gán f_R = f_L, làm \|f_L − f_R\| = 0 | Sai sinh lý: thiếu ảnh thường do mắt đó bệnh nặng | Dùng **ảnh gốc đầy đủ** 3.500 bệnh nhân. Chỉ loại 8 bệnh nhân có ảnh không phải đáy mắt |
| Không định vị được mắt bệnh | Khi chuyển tuyến, bác sĩ cần biết mắt nào bệnh | **Đầu phụ mức mắt**: in xác suất từng mắt, có AUC mức mắt |
| Công thức và thông số bị mất ký tự trong Word | Người chấm không kiểm tra được | Viết bằng Overleaf, kiểm tra PDF. Mọi thông số nằm trong `configs/` và `runs/*/config.json` |

### 1.3. Quy tắc làm việc rút ra
1. **Mỗi thí nghiệm chỉ đổi một thứ** so với thí nghiệm liền trước.
2. **Không mở tập test để ra quyết định.** Chọn epoch, ngưỡng hay thông số đều chỉ nhìn tập VAL.
3. **Số nào cũng có ± hoặc khoảng tin cậy.** Chênh lệch nhỏ hơn độ lệch chuẩn thì viết là “chưa khác biệt rõ”.
4. **Ảnh nào cũng có ảnh gốc bên cạnh.**
5. **Câu nào trong kết luận cũng phải chỉ ra được con số chứng minh.**

---

## 2. Đặt vấn đề – mục tiêu (bản viết lại)

**Bối cảnh, có số liệu.** Năm 2020, ở người từ 50 tuổi trở lên, đục thủy tinh thể gây mù khoảng 15,2 triệu người, glôcôm khoảng 3,6 triệu người [1]. Các bệnh này, cùng bệnh võng mạc đái tháo đường, AMD và cận thị bệnh lý, đều để lại dấu hiệu trên ảnh đáy mắt. Ảnh đáy mắt rẻ và không xâm lấn.

**Hạn chế hiện nay.** Mỗi ý dưới đây đều cần dẫn chứng:
- Nhiều nghiên cứu chỉ làm **một bệnh trên một ảnh** [2], [3], [5]. Trong ODIR-5K, khoảng 1/6 số bệnh nhân có từ 2 nhãn trở lên (số chính xác lấy từ `fig_labels_per_patient.png`).
- Các mô hình hai mắt trên ODIR như DCNet [9], BFENet [10], Fundus-DeepNet [12] **chỉ dùng ảnh, không dùng tuổi và giới**. Trong khi đó, HyMNet [15] cho thấy thêm tuổi và giới làm F1 tăng từ 0,745 lên 0,771.
- **Mất cân bằng nhãn rất nặng.** Lấy tỷ lệ của lớp H và các lớp hiếm từ biểu đồ phân bố nhãn.

**Vấn đề → mục tiêu (một vấn đề ứng với một mục tiêu):**

| Vấn đề | Mục tiêu cụ thể | Đo bằng gì |
|---|---|---|
| Bệnh nhân có thể mắc nhiều bệnh, trên cả hai mắt | Mô hình đa nhãn mức bệnh nhân, nhận cặp ảnh | Điểm chính thức ODIR; so với DCNet trên cùng cách chia |
| Mô hình hai mắt hiện có bỏ qua tuổi và giới | Thêm nhánh lâm sàng, đo đóng góp riêng của nó | E6 so với E7; `clinical_importance.py` |
| Lớp hiếm bị bỏ sót | Hàm mất mát cho mất cân bằng, ngưỡng theo lớp | Macro-F1, mAP, F1 từng lớp |
| Không biết bệnh ở mắt nào, không biết mô hình nhìn vào đâu | Đầu ra từng mắt, Grad-CAM | AUC mức mắt, hình Grad-CAM |

**Mục tiêu tổng quát** (một câu, khớp với bảng trên): *Xây dựng và đánh giá mô hình học sâu nhận cặp ảnh đáy mắt cùng tuổi và giới, phát hiện đồng thời 8 nhóm bệnh võng mạc ở mức bệnh nhân. So sánh công bằng với mô hình gốc DCNet trên cùng dữ liệu, và chứng minh đóng góp của từng thành phần.*

---

## 3. Pipeline tổng thể

```
 data.xlsx (3.500 BN: tuổi, giới, keywords, 8 nhãn)        Ảnh gốc (7.000 ảnh)
        │                                                          │
        ├─ loại 8 BN có ảnh không phải đáy mắt                     ├─ cắt viền đen → đệm vuông → 512×512 (cache)
        ├─ nhãn phụ từng mắt từ keywords (chỉ làm NHÃN)           ├─ mắt phải lật ngang cố định
        └─ chia 3 fold theo BỆNH NHÂN (phân tầng đa nhãn, seed 42)  └─ tăng cường nhẹ (xoay ±15°, sáng/tương phản)
                              │                                               │
                              ▼                                               ▼
   Tuổi, giới ─► MLP ─► FiLM ─────────┐            ConvNeXt-Tiny dùng chung (mắt trái, mắt phải)
                                      │                              │
                                      │          Transformer hai mắt (chú ý trong mắt + giữa hai mắt)
                                      │                     │                       │
                                      ▼                     ▼                       ▼
                         [max, mean] hai mắt ─► đầu phân loại ─► 8 xác suất BN   đầu phụ ─► 8 xác suất / mắt
                                                        │
                  Huấn luyện: ASL(BN) + 0,3 × ASL(mắt) │ dừng sớm theo Final trên VAL
                                                        ▼
   Đánh giá: điểm ODIR (ngưỡng 0,5) + Macro-AUC/F1, mAP + Brier/ECE + 95% CI bootstrap + so sánh cặp
   Giải thích: Grad-CAM ca đúng / bỏ sót / báo nhầm · phân tích lỗi · vai trò tuổi/giới
```

---

## 4. Dữ liệu

### 4.1. Phiên bản và lý do
Dùng **bộ OIA-ODIR đầy đủ: 5.000 bệnh nhân, 10.000 ảnh**, đúng cách chia của ban tổ chức (benchmark [4]):

| Tập | Bệnh nhân | Ảnh | Vai trò trong đề tài |
|---|---|---|---|
| Training | 3.500 | 7.000 | Huấn luyện + đánh giá bằng **3-fold CV** (so với DCNet [9]) |
| Off-site test | 500 | 1.000 | **Test ngoài 1**: mô hình chưa từng thấy |
| On-site test | 1.000 | 2.000 | **Test ngoài 2**: tập đánh giá cuối của cuộc thi |

- Tập Training lấy từ Kaggle `andrewmvd/ocular-disease-recognition-odir5k` (`data.xlsx` + `Training Images`): đây chính là 3.500 BN Training của OIA-ODIR, giữ nguyên để cách chia fold không đổi giữa các thí nghiệm đã chạy.
- Hai tập test lấy từ Kaggle `jeftaadriel/oia-odir-dataset` (thư mục `Off-site Test Set`, `On-site Test Set`, mỗi thư mục có `Images/` và `Annotation/…(English).xlsx`, cùng định dạng cột với `data.xlsx`).
- Ba con số hay gặp: **6.392** ảnh = bản Kaggle đã tiền xử lý, thiếu ảnh (bản cũ của nhóm dùng); **7.000** ảnh = tập Training; **10.000** ảnh = đủ 3 tập.
- Bản cũ dùng bản Kaggle đã tiền xử lý (6.392 ảnh, thiếu 324 ảnh), nên phải dùng mẹo f_R = f_L và bị phê. Bản gốc không bị thiếu ảnh.
- **Loại 8 bệnh nhân** có keyword *no fundus image / anterior segment image / optic disk photographically invisible*, vì ảnh không phải ảnh đáy mắt dùng được. Ghi rõ con số này trong báo cáo, đây là điều kiện loại trừ. Các ca *lens dust, low image quality, image offset* **vẫn giữ**, vì ảnh thực tế ngoài phòng khám cũng có những lỗi này.

### 4.2. Chia tập
- **3-fold, theo bệnh nhân, phân tầng đa nhãn lặp** (Sechidis 2011), seed 42. Mỗi bệnh nhân được làm test đúng một lần.
- Vì sao 3-fold:
  - (a) DCNet [9] dùng đúng giao thức này, nên kết quả **so sánh được** với bài gốc.
  - (b) Mỗi fold test có khoảng 1.160 bệnh nhân, **gấp khoảng 2,3 lần** tập test cũ (512), nên lớp hiếm có nhiều ca hơn.
  - (c) Gộp 3 fold được dự đoán cho **toàn bộ** bệnh nhân, đủ để bootstrap.
- Trong mỗi fold, 10% phần train làm **VAL** để dừng sớm và chọn ngưỡng.
- Kiểm tra rò rỉ dữ liệu: hai mắt của một người luôn nằm cùng một tập.
- **Test ngoài** (`external_test.py`): 3 mô hình của 3 fold dự đoán off-site và on-site; báo cáo từng fold (trung bình ± độ lệch chuẩn) và **trung bình xác suất 3 fold** (trọng số bằng nhau, không tinh chỉnh – khác ensemble có trọng số của bản cũ). Ở tập test ngoài **không loại ca nào**, để so được với benchmark [4]. Ngưỡng 0,5.
- Vì sao không dùng off-site làm VAL như benchmark: để giữ đúng giao thức 3-fold của DCNet và để có **hai** tập kiểm định độc lập.

### 4.3. Tiền xử lý (từng bước đều có ảnh trước/sau trong `fig_preprocessing.png`)

| Bước | Làm gì | Vì sao |
|---|---|---|
| Cắt viền đen | Tìm hộp bao các điểm ảnh có độ sáng > 12, cắt bỏ phần ngoài | Ảnh ODIR từ nhiều máy, phần viền đen chiếm diện tích khác nhau. Cắt đi để mô hình không học theo “kiểu máy chụp” |
| Đệm thành ảnh vuông | Thêm viền đen đều hai bên | Resize thẳng ảnh chữ nhật sẽ **méo đĩa thị**, làm sai hình dạng gai thị, mà đây là dấu hiệu chính của glôcôm |
| Đưa về 512, rồi 448 khi huấn luyện | Cache 512 một lần, sau đó resize về 448 | Lưu cache để không phải đọc ảnh gốc 2–3 nghìn pixel mỗi epoch |
| CLAHE (tuỳ chọn, mặc định **tắt**) | Tăng tương phản cục bộ trên kênh L | Bản cũ dùng Ben Graham + CLAHE nhưng không có ablation. Bản này giữ ảnh gần ảnh thật. Nếu còn GPU, có thể thử thêm một thí nghiệm bật CLAHE |
| Chuẩn hoá ImageNet | Trừ trung bình, chia độ lệch chuẩn | Backbone được tiền huấn luyện với phân bố này |

**Hạn chế của ảnh cần nêu trong báo cáo:**
- Ảnh từ nhiều máy, độ sáng và màu khác nhau.
- Một số ảnh bị bụi ống kính, lệch tâm, mờ (lấy ví dụ từ `fig_special_cases.png`).
- Đục thuỷ tinh thể nặng làm cả ảnh bị nhoè.
- Thu nhỏ ảnh về 448 có thể làm mất vi phình mạch, ảnh hưởng đến lớp D và H.

### 4.4. Tăng cường dữ liệu: vì sao chỉ dùng các phép này
Giải phẫu đáy mắt có hướng cố định:
- Đĩa thị nằm **phía mũi** (bên phải ảnh mắt phải, bên trái ảnh mắt trái).
- Hoàng điểm nằm phía thái dương.
- Cung mạch trên và cung mạch dưới đối xứng qua đường ngang.

| Phép biến đổi | Dùng? | Lý do |
|---|---|---|
| Xoay ±15° | ✔ | Giống bệnh nhân hơi nghiêng đầu khi chụp. Vị trí đĩa thị và hoàng điểm không đổi |
| Thu phóng ±5%, dịch ±3% | ✔ | Giống khác biệt về khoảng cách và căn chỉnh khi chụp |
| Độ sáng / tương phản ±15% | ✔ | Giống khác biệt giữa các máy và mức đồng tử giãn. Giữ biên độ nhỏ để **không tạo dấu hiệu giả** (ví dụ ảnh tối giống đục thuỷ tinh thể) |
| Lật dọc | ✘ (bản cũ có) | Đảo cung mạch trên–dưới, tạo ra ảnh **không có thật** về giải phẫu |
| Xoay 90°, 180° | ✘ (bản cũ có) | Đĩa thị và hoàng điểm nằm sai chỗ |
| Đổi màu (hue) | ✘ | Màu đáy mắt mang thông tin bệnh (nhợt, xuất huyết) |
| **Lật ngang mắt phải, CỐ ĐỊNH, không ngẫu nhiên** | ✔ | Mắt phải lật ngang có cùng hướng giải phẫu với mắt trái (đĩa thị về cùng một phía). Backbone dùng chung chỉ phải học **một** hướng. Đây không phải tăng cường mà là chuẩn hoá hướng |

---

## 5. Chọn bài báo gốc – từ hạn chế đến đề xuất

| Bài | Làm gì | Hạn chế (giảng viên yêu cầu nêu trước khi đề xuất) | Nhóm xử lý bằng |
|---|---|---|---|
| Li 2021 [4] (benchmark ODIR) | CNN, cộng hoặc nhân đặc trưng hai mắt | Chỉ là baseline. Lớp hiếm và nhãn O rất khó | **E1** tái hiện làm baseline. ASL cho lớp hiếm |
| Wang 2020 [6] | EfficientNet ensemble, ghép đặc trưng trái\|phải | Phụ thuộc thứ tự trái/phải. Không có lâm sàng | Gộp **đối xứng** max/mean, tráo mắt khi huấn luyện |
| **He 2021 – DCNet [9] (BÀI GỐC)** | ResNet-101 + tương quan dày đặc hai mắt, 3-fold CV, Final 0,827 | Không dùng dữ liệu lâm sàng. Backbone cũ, nặng (~44M tham số). Không định vị được mắt bệnh | **E2** tái hiện → **C1** backbone ConvNeXt-T, **C2** Transformer hai mắt, **C3** nhánh lâm sàng, **C4** đầu phụ mức mắt |
| Ou 2022 – BFENet [10] | Hai luồng tương tác, có chú ý | Không có lâm sàng. Số liệu chỉ có từ bảng thứ cấp | Không tái hiện, chỉ trích dẫn |
| Li 2022 – BFPC-Net [11] | ResNet50 + chú ý | Chia 80/20 theo **ảnh** trên bản Kaggle, F1 99% → nghi rò rỉ dữ liệu | Chỉ nêu để cảnh báo về cách chia tập |
| Al-Fahdawi 2024 [12] | Hợp nhất hai mắt, kết quả rất cao | Giao thức off-site khác, hệ thống phức tạp | Không so trực tiếp |
| Sivaz 2024 [7] | EfficientNet-B5 + ML-Decoder | Làm trên từng ảnh, không hợp nhất hai mắt | – |
| HyMNet [15] | Ảnh + tuổi/giới (ghép muộn) | Một bệnh, một ảnh | Áp dụng cho đa nhãn, hai mắt (**E5**), rồi cải tiến thành FiLM (**E5b**) |
| Bản cũ của nhóm | ConvNeXt + EffNet ensemble, nhiều hậu xử lý | Các lỗi ở Mục 1.2 | Toàn bộ Mục 1 |

**Lý do chọn DCNet làm bài gốc:**
- Đúng bài toán: đa nhãn, mức bệnh nhân, cặp ảnh, ODIR.
- Giao thức đánh giá rõ ràng và có số liệu để so.
- Kiến trúc vừa sức một nhóm sinh viên tái hiện.
- Hạn chế của nó (không có lâm sàng) **chính là tên đề tài**.

---

## 6. Vì sao chọn mô hình này

### 6.1. Backbone

| Backbone | Tham số | ImageNet top-1 | Vai trò trong đề tài |
|---|---|---|---|
| ResNet-101 | ≈ 44,5M | ≈ 77% (bản torchvision) | **Bắt buộc** để tái hiện đúng DCNet (E2) |
| **ConvNeXt-Tiny** | ≈ 28,6M | 82,1% [14] | **Chọn làm backbone chính** |
| EfficientNet-B3 | ≈ 12M | ≈ 82% | Đối chứng: backbone của bản cũ (E3b) |

**Lý do chọn ConvNeXt-Tiny:**
- (1) Ít tham số hơn ResNet-101 khoảng 1,5 lần nhưng chính xác hơn trên ImageNet.
- (2) Nhân tích chập 7×7 nhìn được vùng rộng: quan hệ đĩa thị – hoàng điểm, độ mờ toàn ảnh khi đục thuỷ tinh thể.
- (3) Là CNN thuần nên ra **bản đồ đặc trưng 14×14**, dùng trực tiếp được cho mô-đun hai mắt và Grad-CAM.
- (4) Bản cũ của nhóm đã cho thấy ConvNeXt-T tốt hơn EffNet-B3 trên ODIR. E3 và E3b kiểm tra lại điều này trong điều kiện công bằng.

**Vì sao không dùng ViT hoặc Swin:**
- ODIR chỉ có khoảng 2.100 bệnh nhân train mỗi fold. ViT cần nhiều dữ liệu hơn mới vượt được CNN.
- Mô-đun hai mắt cần bản đồ đặc trưng dạng lưới.

**Chứng minh bằng thực nghiệm:**
- E2 → E3: cùng mô-đun DCNet, chỉ đổi backbone.
- E3 so với E3b: ConvNeXt-T so với EfficientNet-B3.

### 6.2. Khối hai mắt: vì sao Transformer (xattn) thay cho DCNet
- DCNet làm hai phép chú ý **một chiều** (trái nhìn phải, phải nhìn trái), rồi **ghép trái|phải**. Kết quả vì thế phụ thuộc thứ tự hai mắt.
- Khối xattn đưa **tất cả token của hai mắt vào chung một Transformer**. Trong cùng một phép tính, mỗi vùng chú ý được tới cả mắt mình lẫn mắt kia.
- Sau đó gộp **max và mean** của hai mắt:
  - **max** giữ tín hiệu bệnh mạnh nhất của bất kỳ mắt nào. Điều này khớp với cách gán nhãn ODIR: bệnh nhân có bệnh nếu **ít nhất một mắt** có bệnh.
  - **mean** giữ trạng thái chung của hai mắt.
  - Cả hai phép đều **không đổi khi đổi chỗ hai mắt**.
- Khi huấn luyện, tráo chỗ hai mắt với xác suất 0,5 để mô hình không học thuộc vị trí.
- Không dùng |f_L − f_R| như bản cũ. Phép này sai khi thiếu ảnh, và Transformer đã tự học được so sánh giữa hai mắt.
- Chứng minh: E3 → E4 (thêm từng bước), A3 (bỏ khỏi mô hình đầy đủ).

### 6.3. Nhánh lâm sàng: vì sao chỉ có tuổi và giới, vì sao FiLM
- ODIR **chỉ có** tuổi và giới. Không có đường huyết, huyết áp hay thị lực. Đây là hạn chế phải nêu rõ trong báo cáo.
- Tuổi liên quan rõ tới đục thuỷ tinh thể (C) và AMD (A). Xem `fig_age_by_class.png`.
- Đầu vào gồm 5 giá trị: tuổi đã chuẩn hoá, cờ thiếu tuổi, nam, nữ, cờ thiếu giới. **Cờ thiếu** giúp mô hình phân biệt được “tuổi trung bình” với “không biết tuổi”.
- Thử hai cách hợp nhất:
  - **Ghép muộn** (E5, giống HyMNet [15]): vector lâm sàng được ghép cạnh vector ảnh.
  - **FiLM** (E5b, đề xuất): vector lâm sàng sinh ra hệ số γ và β để **điều chỉnh** vector ảnh, z' = z·(1+γ) + β. Ý tưởng: cùng một hình ảnh mờ, ở người 75 tuổi thì nghĩ nhiều đến đục thuỷ tinh thể hơn ở người 30 tuổi. Tuổi thay đổi *cách đọc* ảnh, không chỉ là thêm một đặc trưng.
- Lớp FiLM được **khởi tạo bằng 0**, nên ban đầu z' = z. Mô hình xuất phát đúng như khi không có lâm sàng, và chỉ dùng tuổi/giới khi điều đó thật sự giúp giảm loss.
- **Dropout lâm sàng 10%**: khi huấn luyện, 10% bệnh nhân bị giấu tuổi và giới. Việc này giúp mô hình (a) chạy được khi bệnh án thiếu thông tin, (b) không dựa quá nhiều vào tuổi mà bỏ qua ảnh.
- Chứng minh:
  - E4 → E5 → E5b: thêm lâm sàng, so sánh hai cách hợp nhất.
  - E6 so với E7: bỏ lâm sàng khỏi mô hình đầy đủ, huấn luyện lại.
  - `clinical_importance.py`: giấu hoặc xáo trộn tuổi, giới **lúc suy luận**, không cần huấn luyện lại.

### 6.4. Đầu phụ mức mắt (nhãn lấy từ keywords)
- ODIR có keyword chẩn đoán **riêng cho từng mắt**, nhưng bài gốc chỉ dùng nhãn mức bệnh nhân. Nhóm chuyển keyword thành nhãn cho từng mắt (ví dụ “moderate non proliferative retinopathy” → D).
- Nhãn này **chỉ dùng làm mục tiêu huấn luyện phụ**, không bao giờ làm đầu vào, nên không rò rỉ dữ liệu.
- Lợi ích:
  - (1) Thêm tín hiệu học: mô hình biết *mắt nào* gây ra nhãn bệnh nhân.
  - (2) **Định vị được mắt bệnh**, giải quyết hạn chế của bản cũ.
- Mắt có keyword không phân loại được thì bị loại khỏi loss phụ (có mask).
- Chứng minh: A1 (bỏ đầu phụ), AUC mức mắt trong `analysis.py`.

### 6.5. Hàm mất mát: Asymmetric Loss (ASL)
- Trong bài toán đa nhãn, mỗi bệnh nhân có khoảng 1–2 nhãn dương trên 8 nhãn, phần lớn là nhãn âm *dễ*. Với BCE, các nhãn âm dễ này chiếm phần lớn gradient.
- ASL (Ridnik và cs., ICCV 2021) giảm trọng số nhãn âm dễ bằng hệ số (p)^γ− với γ− = 4, đồng thời bỏ qua nhãn âm có p < 0,05. Mô hình nhờ đó tập trung vào nhãn dương và nhãn âm khó.
- Vì sao không dùng `pos_weight` như bản cũ: `pos_weight` làm xác suất bị đẩy lên, kéo theo Brier và ECE kém đi. ASL giải quyết đúng vấn đề “quá nhiều nhãn âm dễ”.
- Chứng minh: A2 (thay ASL bằng BCE).

---

## 7. Vì sao chọn từng thông số

**Nguyên tắc:** giá trị mặc định lấy từ **tài liệu gốc hoặc thực hành chuẩn khi tinh chỉnh**. Những thông số **mới của nhóm** (không có sẵn trong tài liệu) được **dò trên tập VAL của fold 0** bằng `sweep.py`. Không thông số nào được chọn bằng cách nhìn tập test.

| Thông số | Giá trị | Lý do | Nguồn | Kiểm chứng |
|---|---|---|---|---|
| Kích thước ảnh | 448 | Lớn hơn 384 của bản cũ để giữ tổn thương nhỏ. 448/32 = 14×14 token, vừa cho Transformer. Batch 16 bệnh nhân vừa bộ nhớ T4 | Thực nghiệm bộ nhớ | `sweep.py --param img_size` (384 so với 448) |
| Batch | 16 bệnh nhân (32 ảnh) | Lớn nhất vừa 15 GB với AMP | Đo trên T4 | – |
| Optimizer | AdamW | Chuẩn cho ConvNeXt và Transformer | [14] | – |
| lr backbone / lr phần mới | 1e-4 / 1e-3 | Backbone đã học trên ImageNet nên cập nhật nhỏ để không phá đặc trưng. Phần mới khởi tạo ngẫu nhiên nên cần lr lớn hơn 10 lần (học suất phân tầng) | Thực hành tinh chỉnh chuẩn | `sweep.py --param lr_backbone` (5e-5 / 1e-4 / 2e-4) |
| Weight decay | 0,05 | Giá trị dùng khi huấn luyện ConvNeXt | [14] | – |
| Warmup + cosine | 1 epoch tăng tuyến tính, sau đó giảm theo cosine | Tránh bước cập nhật lớn ở đầu làm hỏng trọng số tiền huấn luyện, rồi giảm dần để hội tụ | Thực hành chuẩn | Đường học `fold*_log.csv` |
| Epoch / dừng sớm | tối đa 30 / patience 6 | Theo dõi Final trên VAL; nếu `best_epoch` thường sát 29 thì tăng số epoch | Đường học E2 | `best_epoch` trong kết quả |
| Drop path | 0,1 (ConvNeXt-T), 0 (ResNet) | Mặc định của ConvNeXt-T. ResNet gốc không có | [14] | – |
| Dropout đầu phân loại | 0,3 | Dữ liệu nhỏ (~2.100 BN mỗi fold), cần chống quá khớp | Thực hành | – |
| Transformer hai mắt | 2 lớp, 256 chiều, 8 đầu | Nhỏ có chủ đích: khoảng 1,6M tham số so với 28M của backbone, tránh quá khớp | Thiết kế | `sweep.py --param xattn_layers` (1/2/4) |
| ASL γ−, γ+, clip | 4, 0, 0,05 | Giá trị khuyến nghị của tác giả ASL | Ridnik 2021 | `sweep.py --param gamma_neg` (2/4) |
| Trọng số loss phụ λ | 0,3 | Nhiệm vụ phụ không được lấn át nhiệm vụ chính (nhãn bệnh nhân là chuẩn vàng, nhãn mắt từ keyword còn nhiễu) | **Mới, phải dò** | `sweep.py --param aux_weight` (0,1/0,3/0,6) |
| Dropout lâm sàng | 0,1 | Chịu được thiếu dữ liệu, không lệ thuộc vào tuổi | **Mới, phải dò** | `sweep.py --param clin_dropout` (0/0,1/0,3) |
| Tráo mắt | 0,5 | Hai thứ tự được thấy với tần suất bằng nhau | Lý thuyết | – |
| Ngưỡng theo lớp | quét 0,05–0,95 trên VAL | Lớp hiếm cần ngưỡng thấp hơn 0,5 | – | Báo cáo **riêng**, không thay kết quả chính |
| Seed | 42 | Tái lập được cách chia và khởi tạo | – | – |

**Cách viết vào báo cáo:**
> *“Siêu tham số của backbone và bộ tối ưu theo công thức của ConvNeXt [14]; tham số của ASL theo khuyến nghị của tác giả. Hai siêu tham số mới của nhóm (λ, dropout lâm sàng) được chọn bằng tìm kiếm lưới trên tập kiểm định của fold 0; tập kiểm tra không được dùng ở bước này (Bảng …).”*

---

## 8. Hai câu hỏi ở slide 15

### 8.1. “Làm thế nào để chọn được các trọng số tối ưu?”
Bản cũ: trọng số w_c của ensemble và ngưỡng τ_c đều được chọn trên tập VAL nhỏ, kèm số hạng phạt tự đặt. Không có cách nào kiểm tra lựa chọn đó có hợp lý không. Bản này **bỏ ensemble** để không còn w_c, và trả lời câu hỏi cho ba loại “trọng số” như sau:

| Loại “trọng số” | Chọn bằng cách nào | Bằng chứng |
|---|---|---|
| **Trọng số mạng** (các tham số đã học) | Huấn luyện bằng gradient. **Lưu epoch có Final cao nhất trên VAL** (dừng sớm) | `fold*_log.csv`: vẽ đường loss và Final theo epoch, đánh dấu epoch được chọn |
| **Siêu tham số** (lr, λ, γ…) | Lấy giá trị mặc định từ tài liệu (Mục 7). Thông số mới thì **tìm kiếm lưới trên VAL của fold 0** | `runs/sweep_summary.csv`. Nếu chênh lệch < 0,005 thì giữ mặc định, vì khác biệt nằm trong nhiễu |
| **Ngưỡng quyết định** | Mỗi lớp chọn ngưỡng tối đa F1 trên VAL | Báo cáo song song cột ngưỡng 0,5 và cột ngưỡng tối ưu, để người đọc thấy ngưỡng đóng góp bao nhiêu |

### 8.2. “Nếu bỏ phần chiếm phần lớn nhất đi thì ảnh hưởng gì đến model?”
Bốn cách trả lời, đều có số liệu:

1. **Phần nào chiếm nhiều tham số nhất?** `params.json` in số tham số theo từng khối. Backbone chiếm khoảng 90% (khoảng 28M trên khoảng 30M). Số chính xác lấy từ file, không lấy từ hướng dẫn này.
2. **Bỏ việc học của phần đó** (A4: đóng băng backbone, chỉ học khối hai mắt, nhánh lâm sàng và đầu phân loại). Mức giảm Final so với E6 cho biết tinh chỉnh backbone đóng góp bao nhiêu.
3. **Bỏ từng thành phần khỏi mô hình đầy đủ** (bảng bỏ-một-thành-phần):

| So sánh | Thành phần bị bỏ |
|---|---|
| E6 so với E7 | Dữ liệu lâm sàng (huấn luyện lại) |
| E6 so với A1 | Đầu phụ mức mắt |
| E6 so với A2 | ASL (thay bằng BCE) |
| E6 so với A3 | Transformer hai mắt (thay bằng DCNet) |
| E6 so với A4 | Tinh chỉnh backbone |

   Thành phần nào làm ΔFinal âm nhiều nhất là thành phần quan trọng nhất. Dùng `analysis.py --compare` để biết chênh lệch đó có ý nghĩa thống kê hay không (p < 0,05).
4. **Bỏ thông tin đầu vào mà không cần huấn luyện lại** (`clinical_importance.py`): giấu tuổi, giấu giới, giấu cả hai, xáo trộn tuổi. Nếu AUC của C và A giảm khi giấu tuổi, đó là bằng chứng mô hình thật sự dùng tuổi cho đúng các bệnh liên quan đến tuổi.

---

## 9. Kế hoạch thí nghiệm và ngân sách GPU

Thời gian ước tính theo lần chạy E2 đầu tiên: khoảng 2,7 giờ cho 3 fold trên T4. Kaggle cho 30 giờ GPU mỗi tuần.

| Ưu tiên | Thí nghiệm | Trả lời câu hỏi | Giờ GPU (≈) |
|---|---|---|---|
| **Bắt buộc** | E2 – tái hiện DCNet (chạy lại với tăng cường mới) | Bài gốc trên cùng dữ liệu | 2,7 |
| | E3 – ConvNeXt + DCNet | Lý do chọn backbone | 2,5 |
| | E4 – ConvNeXt + xattn | Khối hai mắt mới có giúp không | 2,5 |
| | **E6 – mô hình đầy đủ** (+ phân tích, Grad-CAM, vai trò lâm sàng) | Kết quả chính | 3 |
| | E7 – E6 bỏ lâm sàng | Đóng góp của tuổi/giới | 2,5 |
| | E0 – chỉ dùng lâm sàng (CPU) | Lâm sàng một mình được bao nhiêu | 0 |
| **Nên có** | E5b – thêm FiLM, chưa có nhãn phụ và ASL | Chuỗi thêm từng bước đầy đủ | 2,5 |
| | A1, A2 – bỏ nhãn phụ, bỏ ASL | Bảng bỏ-một-thành-phần | 5 |
| | A4 – đóng băng backbone | Câu hỏi slide 15 | 1,5 |
| **Nếu còn thời gian** | E3b (EffNet-B3), E5 (ghép muộn), A3, E1 | Đối chứng thêm | 9 |
| | `sweep.py` cho aux_weight và lr_backbone | Kiểm chứng thông số | ≈ 1 giờ mỗi giá trị |

Tổng phần bắt buộc và nên có: khoảng 25 giờ, vừa trong một tuần Kaggle. Phần còn lại để sang tuần sau.

---

## 10. Chạy trên Kaggle từng bước

### 10.1. Chuẩn bị (làm một lần)
1. Trang dataset **odir-mlclin-code** → **⋮ → New Version** → tải `odir_mlclin.zip` mới lên → Create.
2. Mở notebook ở chế độ **Edit** → khung Input → dataset `odir-mlclin-code` → chọn cập nhật lên phiên bản mới nhất.
3. **Settings → Accelerator → GPU T4 x2**. **Internet → On**.
4. **Xoá ô vá lỗi cũ**, vì bản mới đã có sẵn các sửa đổi.

### 10.2. Các ô của notebook (giữ cố định)
**Ô 1 – chép code và cài thư viện**
```python
import glob, os, shutil
src = os.path.dirname(glob.glob('/kaggle/input/**/odir_mlclin/train.py', recursive=True)[0])
shutil.copytree(src, '/kaggle/working/odir_mlclin', dirs_exist_ok=True)
%cd /kaggle/working/odir_mlclin
!pip install -q timm albumentations tabulate
!nvidia-smi --query-gpu=name,memory.total --format=csv
```
**Ô 2 – đường dẫn, tiền xử lý (Training + 2 tập test ngoài), kiểm tra**
```python
ANN = "/kaggle/input/datasets/andrewmvd/ocular-disease-recognition-odir5k/ODIR-5K/ODIR-5K/data.xlsx"
IMG = "/kaggle/input/datasets/andrewmvd/ocular-disease-recognition-odir5k/ODIR-5K/ODIR-5K/Training Images"
OIA = "/kaggle/input/datasets/jeftaadriel/oia-odir-dataset"
SET = f"data.annotations={ANN} data.image_dir=cache/img512"
!python -m src.preprocess --src "$IMG" --dst cache/img512 --size 512
!python -m src.preprocess --src "$OIA/Off-site Test Set/Images" --dst cache/offsite512 --size 512
!python -m src.preprocess --src "$OIA/On-site Test Set/Images" --dst cache/onsite512 --size 512
!python tests/smoke_test.py
```
(Cần thêm dataset `jeftaadriel/oia-odir-dataset` vào Input. Kiểm tra lại đường dẫn `OIA` bằng `!ls /kaggle/input/datasets/`.)

**Ô 3 – một thí nghiệm** (mỗi Version chỉ đổi tên thí nghiệm ở ô này)
```python
!bash run_experiment.sh e2_dcnet_resnet101 "{SET}" "{OIA}"
```
`run_experiment.sh` lần lượt làm:
- Huấn luyện 3 fold.
- `analysis.py`: CI, phân tích lỗi, Brier/ECE.
- `clinical_importance.py`: chỉ chạy nếu mô hình có nhánh lâm sàng.
- `gradcam.py --auto`.
- `external_test.py`: đánh giá trên off-site và on-site (khoảng 5 phút, chỉ khi có tham số thứ ba).
- Nén kết quả thành `results_<tên>.zip`, không kèm file `.pt`.

### 10.3. Chạy
1. Trước khi chạy thật, chạy thử nhanh một lần trong phiên tương tác:
   `!python train.py --config configs/e6_proposed_full.yaml --folds 0 --set {SET} train.epochs=1 data.limit=200`
   Thấy dòng `[TEST fold 0]` là ổn.
2. Sửa ô 3 thành thí nghiệm cần chạy → **Save Version → Save & Run All (Commit) → Save**.
3. Tắt phiên tương tác (⏻). Tắt máy cũng được.
4. Khi xong, vào Version đó → tab **Output** → tải `results_<tên>.zip`.
5. Kiểm tra cuối Logs có dòng `XONG: results_...zip`. **Không tin chữ “Successful”** của Kaggle: lệnh `!` bị lỗi thì notebook vẫn báo Successful.

**Lần commit đầu tiên**, thêm vào cuối ô 2 dòng vẽ hình dữ liệu (chạy bằng CPU, khoảng 1 phút):
`!python viz_data.py --annotations "$ANN" --raw_dir "$IMG" --oia_root "$OIA" --out figs && zip -qr figs.zip figs`
(có thêm `fig_split_distribution.png` và `split_stats.csv`: phân bố nhãn của 3 tập)

**Dò thông số** (tuỳ chọn), mỗi tham số một Version:
`!python sweep.py --param aux_weight --extra {SET}`

### 10.4. Thí nghiệm đã chạy trước khi có test ngoài (ví dụ E2 Version 4)
Không cần huấn luyện lại – dùng lại checkpoint trong Output của Version đó:
1. Mở notebook (Edit) → **Add Input** → **Your Work** → **Notebooks** → chọn chính notebook này (Version đã chạy E2).
2. Chạy ô 1, ô 2 (chỉ cần hai dòng tiền xử lý test ngoài), rồi:
```python
RUN = glob.glob('/kaggle/input/**/runs/e2_dcnet_resnet101', recursive=True)[0]; print(RUN)
!python external_test.py --run "$RUN" --out runs/e2_dcnet_resnet101 --oia_root "$OIA"
!zip -qr results_e2_external.zip runs/e2_dcnet_resnet101/analysis
```
3. Tải `results_e2_external.zip` (Output bên phải) và giải nén chồng vào thư mục kết quả E2.

### 10.5. Gộp kết quả (không cần GPU)
1. Giải nén mọi `results_*.zip` vào cùng một thư mục `runs/`. Có thể làm trên máy cá nhân (cần Python với pandas, scikit-learn, matplotlib, tabulate) hoặc trên một notebook Kaggle CPU, sau khi tải các zip lên thành dataset `odir-results`.
2. Chạy:
```bash
python baseline_clinical.py --annotations data.xlsx --splits runs/splits.csv     # E0
python summarize.py --runs runs                                                  # bảng in đậm, CSV/MD/LaTeX
python analysis.py --run runs/e6_proposed_full --compare runs/e2_dcnet_resnet101 --annotations data.xlsx
python analysis.py --run runs/e6_proposed_full --compare runs/e7_full_no_clinical --annotations data.xlsx
# so sánh trên tập test ngoài (cần file nhãn của đúng tập đó cho phần phân tích lỗi)
python analysis.py --run runs/e6_proposed_full --compare runs/e2_dcnet_resnet101 --source external_onsite --annotations "on-site test annotation (English).xlsx"
```
`summarize.py` có thêm bảng **6. Test ngoài** (off-site, on-site; in đậm tốt nhất; CI 95%).

---

## 11. Viết slide và báo cáo

### 11.1. Hình và bảng cho từng slide

| Slide | Nội dung | Lấy từ |
|---|---|---|
| 1 | Tên đề tài, nhóm | – |
| 2 | **Mục lục** | – |
| 3 | Đặt vấn đề: bối cảnh có số liệu, hạn chế có trích dẫn, vấn đề ↔ mục tiêu | Mục 2 |
| 4 | **Pipeline** | Mục 3 |
| 5–6 | Review y văn: **in đậm DCNet [9]**, cột hạn chế | Mục 5 |
| 7 | Timeline (đã cập nhật) | Mục 11.5 |
| 8 | Dataset: 3 tập (Training / Off-site / On-site), biểu đồ cột có %, số nhãn trên mỗi BN, tuổi theo bệnh | `figs/fig_split_distribution.png`, `split_stats.csv`, `fig_label_distribution.png`, `fig_labels_per_patient.png`, `fig_age_by_class.png` |
| 9 | Chia tập: 3-fold theo bệnh nhân, kiểm tra không rò rỉ | Mục 4.2 |
| 10 | Tiền xử lý: ảnh gốc → từng bước, kèm hạn chế của ảnh | `fig_preprocessing.png`, `fig_special_cases.png` |
| 11 | Tăng cường dữ liệu và lý do sinh lý | `fig_augmentation.png`, `fig_mirror_right.png`, bảng 4.4 |
| 12 | Từ hạn chế → đề xuất (C1–C4) | Mục 5 |
| 13 | Kiến trúc | Mục 3, 6 |
| 14 | Thông số và cách chọn | Mục 7, `sweep_summary.csv` |
| 15 | Độ đo: điểm ODIR chính thức, Macro, Brier/ECE, CI | Mục 1.2 |
| 16 | **Kết quả 1:** tái hiện DCNet + chuỗi E0→E7 (in đậm) | `runs/table1.*` |
| 17 | **Kết quả 2:** bỏ-một-thành-phần + đóng băng backbone + vai trò tuổi/giới | `runs/table2.*`, `clinical_importance.csv` |
| 18 | Kết quả theo lớp, khoảng tin cậy | `table3.*`, `bootstrap_ci.json` |
| 18b | **Test ngoài off-site / on-site**, so với benchmark [4] | `runs/table6.*`, `analysis/external_*_metrics.json` |
| 19 | Grad-CAM: ca đúng, ca bỏ sót, ca báo nhầm | `analysis/gradcam/*.png` |
| 20 | Phân tích lỗi: vì sao G và H khó | `confusion_per_class.csv`, `error_cases.csv` |
| 21 | Kết luận | Mục 11.3 |
| 22 | Hạn chế ↔ hướng phát triển | Mục 11.4 |
| 23 | Tài liệu tham khảo | – |

### 11.2. Quy tắc trình bày kết quả
- Bảng chính dùng **ngưỡng 0,5**. Ghi “trung bình ± độ lệch chuẩn qua 3 fold”.
- **In đậm** giá trị tốt nhất (`summarize.py` làm sẵn).
- Đặt dòng “DCNet – số liệu công bố” ngay trên dòng “DCNet – nhóm chạy lại”.
- Mỗi kết luận “A tốt hơn B” phải kèm p-value từ `analysis.py --compare`. Nếu p ≥ 0,05, viết là *“cao hơn nhưng chưa có ý nghĩa thống kê”*.

### 11.3. Viết kết luận đơn giản, bằng lời của nhóm
Giảng viên nhận ra văn do AI viết: câu dài, nhiều tính từ, liệt kê kỹ thuật. Nên viết **mỗi câu một ý, có số**. Ví dụ khung (điền số thật):
- “Nhóm chạy lại được DCNet trên ODIR, đạt Final … so với … trong bài gốc.”
- “Đổi sang ConvNeXt-Tiny và khối Transformer hai mắt, Final tăng từ … lên … (p = …).”
- “Thêm tuổi và giới giúp tăng … điểm. Tăng rõ nhất ở đục thuỷ tinh thể và AMD, hai bệnh liên quan đến tuổi.”
- “Mô hình vẫn yếu ở tăng huyết áp (F1 …) và glôcôm (F1 …).”

Tránh các câu kiểu: *“xây dựng thành công hệ thống mạnh mẽ”*, *“nâng cao đáng kể độ chính xác và an toàn”*.

### 11.4. Hạn chế ↔ hướng phát triển (mỗi hướng giải quyết đúng một hạn chế)

| Hạn chế | Hướng phát triển |
|---|---|
| Lâm sàng chỉ có tuổi và giới | Thu thập thêm đường huyết, huyết áp, thời gian mắc tiểu đường (đặc biệt cho D và H) |
| Ảnh 448 px có thể mất vi tổn thương | Thử 512–768 px, hoặc cắt ô quanh hoàng điểm và đĩa thị |
| Nhãn mắt suy ra từ keyword còn nhiễu | Nhờ bác sĩ gán lại nhãn cho một tập con, đo độ khớp |
| Test ngoài off-site/on-site vẫn cùng nguồn (bệnh viện Trung Quốc, cùng công ty thu thập) | Kiểm định trên dữ liệu khác nguồn, ví dụ bệnh nhân Việt Nam |
| Nhãn O không đồng nhất | Tách O thành các nhóm có ý nghĩa (màng trước võng mạc, drusen…) |
| Ngưỡng chọn trên tập VAL nhỏ | Dùng tập VAL lớn hơn hoặc chọn ngưỡng theo mục tiêu độ nhạy lâm sàng (ví dụ độ nhạy ≥ 90%) |

### 11.5. Timeline (cập nhật thêm các việc mới)

| Tuần | Việc |
|---|---|
| W1–W2 | Khảo sát bệnh võng mạc, bài toán đa nhãn |
| W3–W4 | Review y văn, chọn ODIR-5K |
| W5–W6 | Bản 1: pipeline, ConvNeXt + EffNet ensemble |
| W7 (23/11) | Báo cáo giữa kỳ, nhận góp ý |
| **W8** | **Chọn bài gốc DCNet, tái hiện trên cùng cách chia (E2); chuyển sang 3-fold CV và ảnh gốc đầy đủ; sửa tăng cường dữ liệu** |
| **W9** | **Chuỗi E3→E7, bỏ-một-thành-phần A1–A4, dò thông số** |
| **W10** | **Test ngoài trên OIA-ODIR off-site/on-site (1.500 BN), CI bootstrap, so sánh cặp, Grad-CAM, phân tích lỗi, vai trò tuổi/giới** |
| W11 | Viết báo cáo IEEE (Overleaf), slide, kiểm tra PDF |

---

## 12. Lỗi thường gặp

| Hiện tượng | Xử lý |
|---|---|
| Kaggle báo Successful nhưng không có kết quả | Xem cuối Logs. Có `Traceback` nghĩa là lỗi. Có `XONG:` nghĩa là chạy được |
| `IndexError` ở ô 1 | Dataset code chưa được thêm vào hoặc chưa cập nhật bản mới |
| `No module named 'src'` | Chưa chạy ô 1 trong phiên này. Bấm **Run All** để chạy theo đúng thứ tự |
| `CUDA out of memory` | Thêm `train.batch_size=8 train.accum_steps=2` vào SET |
| Log có `bỏ N batch` | Có batch lỗi số và đã được bỏ qua. Nếu N lớn thì gửi log để kiểm tra |
| `clinical_importance` hoặc `gradcam` báo thiếu `.pt` | Hai script này phải chạy **trong cùng Version** với `train.py`. `run_experiment.sh` đã làm việc này |
| Kappa ≈ 0 ở vài epoch đầu | Bình thường, mô hình đang đoán toàn 0. Theo dõi AUC |

---

## Tài liệu tham khảo dùng trong hướng dẫn
[1] GBD 2019 Blindness and Vision Impairment Collaborators, *Lancet Glob Health*, 2021. [2] Gour & Khanna, *BSPC*, 2021. [3] Vidivelli và cs., *Sci Rep*, 2025. [4] Li và cs., *Bench 2020 (LNCS)*, 2021. [5] Emir & Colak, *Arq Bras Oftalmol*, 2024. [6] Wang và cs., *IEEE Access*, 2020. [7] Sivaz & Aykut, *Neural Comput Appl*, 2024. [9] He và cs., DCNet, *BSPC*, 2021. [10] Ou và cs., BFENet, *CMPB*, 2022. [11] Li và cs., BFPC-Net, *Micromachines*, 2022. [12] Al-Fahdawi và cs., *Information Fusion*, 2024. [14] Liu và cs., ConvNeXt, *CVPR*, 2022. [15] Baharoon và cs., HyMNet, *Bioengineering*, 2024. [17] Buslaev và cs., Albumentations, *Information*, 2020.
**Cần bổ sung vào danh mục:** Ridnik và cs., *Asymmetric Loss for Multi-Label Classification*, ICCV 2021. Perez và cs., *FiLM*, AAAI 2018. Selvaraju và cs., *Grad-CAM*, ICCV 2017. Sechidis và cs., *On the Stratification of Multi-label Data*, ECML-PKDD 2011. Ba bài cuối trước năm 2020: nếu giữ tiêu chí “từ 2020”, ghi rõ đây là ngoại lệ về phương pháp.

## Bổ sung sau khi có kết quả A2, A3

| Config | Nội dung | Mục đích |
|---|---|---|
| `a3b_dcnet_bce` | A2 nhưng dùng DCNet thay Transformer hai mắt | Kiểm tra DCNet + BCE có vượt A2 không |
| `e7b_final_no_clinical` | A2 bỏ tuổi, giới | Đóng góp riêng của lâm sàng trên mô hình cuối |
| `a1b_final_no_aux` | A2 bỏ đầu phụ từng mắt | Đóng góp riêng của đầu phụ trên mô hình cuối |

Lý do: A2 (BCE) tốt hơn E6 (ASL), A3 cho thấy DCNet ngang hoặc tốt hơn Transformer hai mắt. Hai config cũ `a3_full_dcnet_fusion`, `e7_full_no_clinical` vẫn dùng ASL nên không so sánh công bằng với A2.
