# TRIPOD+AI Checklist – OIA-ODIR

## 1. Thông tin chung

- **Nghiên cứu:** Phân loại đa nhãn bệnh lý võng mạc từ cặp ảnh đáy mắt kết hợp dữ liệu lâm sàng.
- **Bộ dữ liệu:** OIA-ODIR / ODIR-5K.
- **Mô hình:** A2 – ConvNeXt-Tiny + bilateral Transformer + FiLM + auxiliary per-eye head + BCE.
- **Mục đích:** Phát triển và đánh giá mô hình học sâu phân loại đa nhãn.
- **Hướng dẫn:** TRIPOD+AI (2024), Collins et al., BMJ 2024;385:e078378.
- **Phạm vi:** Đối chiếu báo cáo nghiên cứu hiện có, không phải chứng nhận chất lượng hay xác nhận độc lập.

### Quy ước

| Ký hiệu | Ý nghĩa |
|---|---|
| D | Phát triển mô hình |
| E | Đánh giá hiệu năng mô hình |
| D;E | Áp dụng cho cả phát triển và đánh giá |
| Đã báo cáo | Báo cáo có thông tin cơ bản đáp ứng mục |
| Một phần | Có thông tin nhưng chưa đầy đủ |
| Chưa báo cáo | Chưa thấy thông tin trong báo cáo được rà soát |
| Cần xác minh | Cần kiểm tra hồ sơ, mã nguồn hoặc dữ liệu gốc |
| Không áp dụng | Chỉ dùng khi có lý do rõ ràng |

**Lưu ý:** Vị trí được ghi theo tên phần trong báo cáo, không ghi số trang vì chưa đối chiếu trực tiếp bản PDF cuối cùng. Trạng thái cần được cập nhật nếu nhóm bổ sung nội dung vào báo cáo.

## 2. Checklist chi tiết

| Mục | Áp dụng | Nội dung cần báo cáo | Đánh giá hiện tại | Vị trí / bằng chứng | Việc cần làm |
|---|---|---|---|---|---|
| 1 | D;E | Tiêu đề xác định nghiên cứu phát triển/đánh giá mô hình, quần thể và kết quả dự đoán | Một phần | Tiêu đề báo cáo | Nêu rõ đây là nghiên cứu phát triển và đánh giá mô hình phân loại đa nhãn |
| 2 | D;E | Tóm tắt có cấu trúc: bối cảnh, mục tiêu, dữ liệu, phương pháp, kết quả và kết luận | Một phần | Tóm tắt | Rà soát đầy đủ các thành phần theo TRIPOD+AI for Abstracts |
| 3a | D;E | Bối cảnh y tế và lý do phát triển/đánh giá mô hình, có dẫn chứng nghiên cứu trước | Một phần | Đặt vấn đề | Bổ sung bối cảnh sàng lọc bệnh võng mạc và tài liệu liên quan |
| 3b | D;E | Quần thể mục tiêu, mục đích sử dụng, vị trí trong quy trình chăm sóc và người dùng dự kiến | Một phần | Đặt vấn đề; mục tiêu | Nêu rõ mô hình nghiên cứu hỗ trợ sàng lọc, không thay thế chẩn đoán bác sĩ |
| 3c | D;E | Bất bình đẳng sức khỏe đã biết giữa các nhóm nhân khẩu học | Chưa báo cáo | Đặt vấn đề | Bổ sung thảo luận về khác biệt theo tuổi, giới và khả năng tiếp cận dữ liệu; nếu không có dữ liệu thì nêu giới hạn |
| 4 | D;E | Mục tiêu nghiên cứu, phân biệt phát triển và đánh giá mô hình | Đã báo cáo | Mục tiêu nghiên cứu | Duy trì mô tả rõ hai mục tiêu |
| 5a | D;E | Nguồn dữ liệu riêng cho phát triển và đánh giá, lý do lựa chọn và tính đại diện | Một phần | Dữ liệu; thiết kế nghiên cứu | Nêu rõ các tập train, off-site, on-site đều thuộc ODIR |
| 5b | D;E | Thời gian thu thập dữ liệu, thời điểm bắt đầu/kết thúc thu nhận đối tượng và theo dõi nếu có | Chưa báo cáo | Mô tả dữ liệu | Bổ sung ngày/thời gian thu thập nếu nguồn dữ liệu cung cấp; nếu không có, nêu rõ không khả dụng |
| 6a | D;E | Bối cảnh thu thập dữ liệu, số lượng và địa điểm trung tâm | Một phần | Mô tả bộ dữ liệu | Bổ sung thông tin cơ sở, địa điểm và thiết bị nếu có trong tài liệu gốc |
| 6b | D;E | Tiêu chí lựa chọn và loại trừ người tham gia | Một phần | Tiền xử lý dữ liệu | Mô tả tiêu chí loại 8 trường hợp ảnh không phù hợp và lý do |
| 6c | D;E | Điều trị người tham gia và cách xử lý trong phát triển/đánh giá nếu có liên quan | Cần xác minh | Mô tả dữ liệu | Xác minh dữ liệu có thông tin điều trị hay không; nếu không liên quan, giải thích |
| 7 | D;E | Tiền xử lý dữ liệu và kiểm tra chất lượng, kể cả tính nhất quán giữa các nhóm nhân khẩu học | Một phần | Tiền xử lý ảnh | Đã mô tả crop, pad, resize, chuẩn hóa và augmentation; bổ sung tiêu chí kiểm tra chất lượng |
| 8a | D;E | Định nghĩa kết quả dự đoán, thời điểm/cách đánh giá, lý do lựa chọn và tính nhất quán giữa nhóm nhân khẩu học | Một phần | Nhãn và phương pháp | Mô tả rõ 8 nhãn cấp bệnh nhân, nguồn nhãn và cách xác định nhãn |
| 8b | D;E | Nếu đánh giá kết quả cần diễn giải chủ quan, mô tả trình độ và đặc điểm người đánh giá | Cần xác minh | Nguồn nhãn ODIR | Xác minh quy trình gán nhãn và người gán nhãn từ tài liệu bộ dữ liệu |
| 8c | D;E | Các biện pháp làm mù người đánh giá kết quả dự đoán | Cần xác minh | Nguồn nhãn; quy trình đánh giá | Xác minh có làm mù người gán nhãn hay không; không tự khẳng định |
| 9a | D | Lý do lựa chọn các biến dự đoán ban đầu và cách chọn biến trước khi xây dựng mô hình | Một phần | Thiết kế mô hình | Nêu lý do chọn ảnh hai mắt, tuổi và giới |
| 9b | D;E | Định nghĩa các biến dự đoán, cách thức và thời điểm đo lường | Một phần | Dữ liệu đầu vào; tiền xử lý | Mô tả ảnh đáy mắt, tuổi, giới, mã hóa giá trị thiếu và xử lý ảnh từng mắt |
| 9c | D;E | Nếu đo biến dự đoán cần diễn giải chủ quan, mô tả trình độ và đặc điểm người đánh giá | Cần xác minh | Nguồn dữ liệu | Xác minh quy trình đánh giá ảnh và biến đầu vào; giải thích nếu không áp dụng |
| 10 | D;E | Giải thích cách xác định cỡ mẫu riêng cho phát triển và đánh giá, tính đủ của cỡ mẫu và tính toán cỡ mẫu | Một phần | Mô tả dữ liệu; chia tập | Báo cáo số lượng 3.500/500/1.000 và giải thích giới hạn vì chưa có tính toán cỡ mẫu tiền định |
| 11 | D;E | Cách xử lý dữ liệu thiếu và lý do loại bỏ dữ liệu | Một phần | Tiền xử lý; dữ liệu lâm sàng | Mô tả missing age/sex, cờ thiếu, clinical dropout và 8 trường hợp bị loại |
| 12a | D | Cách sử dụng dữ liệu trong phân tích, phân chia tập và cân nhắc yêu cầu cỡ mẫu | Đã báo cáo | Thiết kế thực nghiệm | Duy trì mô tả 3-fold iterative multi-label stratification và phân chia theo bệnh nhân |
| 12b | D | Cách xử lý biến dự đoán: dạng hàm, chuẩn hóa, biến đổi hoặc rescaling | Đã báo cáo | Tiền xử lý; mô hình | Nêu chuẩn hóa tuổi theo TRAIN, chuẩn hóa ảnh và cách mã hóa giới |
| 12c | D | Loại mô hình, lý do lựa chọn, các bước xây dựng, tuning siêu tham số và internal validation | Một phần | Phương pháp; thiết lập huấn luyện | Bổ sung quy trình chọn siêu tham số, early stopping và xác định ngưỡng; làm rõ không dùng TEST để điều chỉnh |
| 12d | D;E | Cách xử lý và định lượng khác biệt tham số/hiệu năng giữa các cụm như bệnh viện hoặc quốc gia | Cần xác minh | Phân tích hiệu năng | Nếu không phân tích theo cụm, nêu rõ; không tự coi các tập off-site/on-site là các trung tâm độc lập |
| 12e | D;E | Các độ đo và biểu đồ đánh giá hiệu năng, lý do lựa chọn | Đã báo cáo | Độ đo; kết quả | Duy trì ODIR Final, Kappa, F1, AUC, Macro-F1, mAP, Brier, ECE và CI |
| 12f | E | Mô tả việc cập nhật mô hình sau đánh giá, ví dụ recalibration | Cần xác minh | Đánh giá mô hình | Nếu không cập nhật mô hình sau đánh giá, ghi rõ không thực hiện |
| 12g | E | Cách tính dự đoán của mô hình khi đánh giá, ví dụ công thức, mã nguồn hoặc API | Một phần | Phương pháp; triển khai | Bổ sung cách ensemble xác suất từ ba fold và cách tạo đầu ra |
| 13 | D;E | Nếu dùng phương pháp xử lý mất cân bằng lớp, nêu lý do, cách làm và hiệu chỉnh sau đó | Một phần | Thiết lập huấn luyện; thí nghiệm | Nêu phân bố nhãn, BCE/ASL, lý do so sánh và ảnh hưởng đến calibration |
| 14 | D;E | Phương pháp đảm bảo công bằng mô hình và lý do lựa chọn | Chưa báo cáo | Kết quả; thảo luận | Bổ sung đánh giá theo tuổi/giới nếu dữ liệu cho phép; nếu không, nêu hạn chế |
| 15 | D | Đầu ra mô hình và cách xác định phân loại/ngưỡng | Một phần | Mô hình; độ đo | Mô tả xác suất 8 nhãn, ngưỡng 0.5 và quy trình lựa chọn ngưỡng nếu có |
| 16 | D;E | Khác biệt giữa dữ liệu phát triển và đánh giá về bối cảnh, tiêu chí lựa chọn, kết quả và biến dự đoán | Một phần | Chia tập dữ liệu | Làm rõ khác biệt giữa TRAIN, off-site và on-site; cùng nguồn ODIR |
| 17 | D;E | Hội đồng đạo đức và chấp thuận tham gia hoặc miễn chấp thuận | Chưa báo cáo | Chưa xác định | Kiểm tra giấy phép/điều khoản sử dụng ODIR và yêu cầu đạo đức của trường; không tự tạo số phê duyệt |
| 18a | D;E | Nguồn tài trợ và vai trò của nhà tài trợ | Chưa báo cáo | Chưa xác định | Bổ sung tuyên bố tài trợ hoặc ghi không có tài trợ nếu đúng |
| 18b | D;E | Xung đột lợi ích và công bố tài chính của tất cả tác giả | Chưa báo cáo | Chưa xác định | Bổ sung tuyên bố xung đột lợi ích sau khi các tác giả xác nhận |
| 18c | D;E | Nơi truy cập đề cương nghiên cứu hoặc tuyên bố không lập đề cương | Chưa báo cáo | Chưa xác định | Bổ sung liên kết đề cương hoặc ghi rõ không có đề cương riêng |
| 18d | D;E | Thông tin đăng ký nghiên cứu hoặc tuyên bố chưa đăng ký | Chưa báo cáo | Chưa xác định | Xác nhận tình trạng đăng ký và ghi chính xác |
| 18e | D;E | Tính sẵn có và điều kiện truy cập dữ liệu nghiên cứu | Một phần | Mô tả dữ liệu | Bổ sung nguồn tải ODIR, điều kiện truy cập và tình trạng chia sẻ dữ liệu xử lý |
| 18f | D;E | Tính sẵn có của mã phân tích, tiền xử lý, huấn luyện và đánh giá | Một phần | Mã nguồn dự án | Bổ sung URL repository, phiên bản/commit và hướng dẫn tái lập nếu được phép công khai |
| 19 | D;E | Sự tham gia của bệnh nhân/công chúng trong thiết kế, thực hiện, báo cáo và phổ biến nghiên cứu hoặc tuyên bố không tham gia | Chưa báo cáo | Chưa xác định | Xác nhận có hay không; ghi rõ nếu không có sự tham gia |
| 20a | D;E | Luồng người tham gia, số lượng có/không có kết quả và thời gian theo dõi nếu có | Một phần | Mô tả dữ liệu; kết quả | Bổ sung sơ đồ luồng 5.000 bệnh nhân và số lượng sau loại trừ |
| 20b | D;E | Đặc điểm người tham gia theo nguồn dữ liệu/bối cảnh, ngày tháng, biến dự đoán, cỡ mẫu, số sự kiện và dữ liệu thiếu | Một phần | Bảng phân bố nhãn | Bổ sung bảng đặc điểm tuổi/giới, dữ liệu thiếu và phân bố theo từng tập nếu có |
| 20c | E | So sánh phân bố biến dự đoán và kết quả giữa dữ liệu đánh giá với dữ liệu phát triển | Một phần | Kết quả off-site/on-site | Bổ sung so sánh phân bố nhãn, tuổi, giới và biến đầu vào giữa các tập |
| 21 | D;E | Số người tham gia và số sự kiện kết quả trong từng phân tích | Một phần | Chia tập; kết quả | Báo cáo số bệnh nhân và số mẫu dương tính trong từng fold, validation và test |
| 22 | D | Chi tiết đầy đủ mô hình để dự đoán trên cá thể mới và cho phép đánh giá/triển khai độc lập | Một phần | Kiến trúc mô hình | Bổ sung cấu hình, mã nguồn, trọng số hoặc hướng dẫn truy cập nếu được phép |
| 23a | D;E | Ước lượng hiệu năng kèm khoảng tin cậy, kể cả nhóm quan trọng nếu có | Đã báo cáo | Bảng kết quả | Duy trì CI 95%; bổ sung phân tích nhóm tuổi/giới nếu dữ liệu cho phép |
| 23b | D;E | Kết quả khác biệt hiệu năng giữa các cụm nếu có khảo sát | Cần xác minh | Kết quả | Nếu không khảo sát theo cụm, ghi rõ không thực hiện; không suy diễn từ tên off-site/on-site |
| 24 | E | Kết quả cập nhật mô hình, mô hình sau cập nhật và hiệu năng tiếp theo | Cần xác minh | Đánh giá mô hình | Nếu không thực hiện cập nhật, ghi rõ không có bước model updating |
| 25 | D;E | Diễn giải tổng thể kết quả, vấn đề công bằng và đối chiếu nghiên cứu trước | Một phần | Thảo luận | Bổ sung ý nghĩa lâm sàng thận trọng, đặc biệt hiệu năng thấp của nhãn H |
| 26 | D;E | Hạn chế và ảnh hưởng tới sai lệch, bất định thống kê và khả năng khái quát | Đã báo cáo | Hạn chế | Giữ các hạn chế về một nguồn dữ liệu, nhãn nhiễu, một seed, thiếu biến lâm sàng và chưa có kiểm định độc lập |
| 27a | D | Cách đánh giá và xử lý đầu vào thiếu hoặc chất lượng kém khi triển khai | Một phần | Tiền xử lý; thảo luận | Nêu cách xử lý ảnh lỗi, ảnh không phải đáy mắt, tuổi/giới thiếu và trường hợp không thể dự đoán |
| 27b | D | Mức độ tương tác và chuyên môn cần thiết của người dùng mô hình | Một phần | Mục đích sử dụng | Nêu mô hình hiện chỉ dùng nghiên cứu, chưa triển khai cho người dùng lâm sàng |
| 27c | D;E | Các bước nghiên cứu tiếp theo về khả năng áp dụng và khái quát hóa | Một phần | Hạn chế; hướng phát triển | Bổ sung kiểm định trên bộ dữ liệu độc lập, đa trung tâm và đánh giá tiền cứu |

## 3. Nhận xét tổng hợp

### Các nội dung đã được báo cáo tương đối rõ

- Mục tiêu phát triển và đánh giá mô hình phân loại đa nhãn.
- Nguồn dữ liệu OIA-ODIR và cách chia các tập dữ liệu.
- Tiền xử lý ảnh đáy mắt và dữ liệu tuổi/giới.
- Kiến trúc A2 và các thí nghiệm ablation.
- Quy trình cross-validation theo bệnh nhân.
- Các độ đo hiệu năng và khoảng tin cậy.
- Một số hạn chế về dữ liệu, nhãn và khả năng khái quát hóa.

### Các nội dung cần ưu tiên bổ sung

1. Thời gian thu thập dữ liệu và thông tin cơ sở/thiết bị.
2. Quy trình tạo nhãn, người đánh giá và tính nhất quán của nhãn.
3. Cơ sở xác định cỡ mẫu.
4. Cách chọn ngưỡng và bảo đảm không sử dụng tập TEST để điều chỉnh mô hình.
5. Phân tích công bằng theo tuổi/giới nếu dữ liệu cho phép.
6. Đạo đức nghiên cứu, tài trợ, xung đột lợi ích, đề cương và đăng ký.
7. Tuyên bố chia sẻ dữ liệu và mã nguồn.
8. Sơ đồ luồng dữ liệu và bảng đặc điểm của từng tập.
9. Khả năng xử lý ảnh chất lượng kém và dữ liệu đầu vào thiếu.

### Lưu ý về thiết kế đánh giá

Tập off-site (500 bệnh nhân) và on-site (1.000 bệnh nhân) được báo cáo là các tập dành riêng cho đánh giá trong ODIR. Tuy nhiên, chúng vẫn thuộc cùng nguồn dữ liệu ODIR, vì vậy không được mô tả là kiểm định độc lập trên một bộ dữ liệu bên ngoài khác.

Kết quả A2 cần được diễn giải cùng các giới hạn: một seed huấn luyện, chưa có xác nhận độc lập trên nguồn dữ liệu khác, nhãn H có hiệu năng thấp và chưa có đánh giá lâm sàng tiền cứu.

## 4. Kết luận tự rà soát

Checklist này là bản đối chiếu báo cáo hiện có với TRIPOD+AI, không phải đánh giá chứng nhận. Các mục chưa có bằng chứng được giữ ở trạng thái "Chưa báo cáo" hoặc "Cần xác minh". Nhóm cần bổ sung thông tin thực tế từ dữ liệu gốc, mã nguồn, hồ sơ nghiên cứu và xác nhận của các thành viên trước khi nộp bản cuối cùng.

## 5. Tài liệu tham khảo

Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378.

Official checklist: https://www.tripod-statement.org/

Supplementary checklist: https://bmjopen.bmj.com/content/bmjopen/14/10/e086655/DC1