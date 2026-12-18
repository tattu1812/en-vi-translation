# T7 — Ghi chú về bộ chú giải

## Phạm vi

Bảng `archive/t7_error_annotations_reviewed.csv` lưu nhận xét cho 50 câu nguồn và 100 bản dịch. Các bản dịch được so sánh với source và reference; mọi `test_index`, câu, BLEU, nhãn ban đầu, bằng chứng ban đầu và trạng thái cần kiểm tra được giữ nguyên. Các trường `*_reviewed_error_types` và `*_reviewed_evidence` lưu đề xuất sau một lần rà soát độc lập.

## Trạng thái

Các trạng thái trong bản chú giải lịch sử phản ánh thời điểm tạo nhãn; kết quả sau rà soát của nhóm nằm trong `t7_error_annotations.csv`. Tất cả hàng có provenance `independent_assistant_review;not_human_verified` và trạng thái `provisional`. Dùng cột review mới nếu nhóm thực hiện adjudication; không ghi đè nhãn hiện có.

## Chuẩn hóa tên cột

Khi chuẩn hóa schema, giá trị được giữ nguyên: nhãn, bằng chứng, confidence và trạng thái ban đầu dùng tiền tố `initial_`; nhãn và bằng chứng sau rà soát dùng tiền tố tên mô hình; cờ ngữ cảnh, ghi chú source/reference, provenance và trạng thái chú giải có tên cột rút gọn, mô tả trực tiếp chức năng.

## Thay đổi và trường hợp cần lưu ý

Tập nhãn của 34/100 prediction thay đổi so với bộ chú giải ban đầu, trải trên 22 câu. Các điều chỉnh đáng chú ý: câu 115 bỏ nhãn omission; câu 470 xem cách dịch “các trung tâm” của LSTM là chấp nhận được; câu 580 và 587 đánh giá Transformer giữ nghĩa tốt hơn; câu 865 chấp nhận cách dịch của Transformer; câu 1057 không xem việc giữ nguyên `we` là omission; câu 1259 chấp nhận ẩn dụ của LSTM nhưng ghi nhận mistranslation ở Transformer.

Reference/source cần kiểm tra riêng ở các câu 115, 249, 293, 408, 749 và 1071. Danh sách đầy đủ nằm trong `reference_source_issue`; danh sách câu cần thêm ngữ cảnh nằm ở `needs_context_review`. Tần suất nhãn được tái tính từ CSV trong `t7_error_statistics.json` và `t7_error_statistics.md`.
