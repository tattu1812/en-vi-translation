# T7 — Rà soát độc lập 50 câu / 100 bản dịch

**Trạng thái:** Đánh giá lần hai do AI hỗ trợ; **chưa phải** nhãn do người đánh giá của nhóm xác nhận. Dựa trên 50 dòng CSV Codex đã xuất; đối chiếu lần lượt `source_en`, `reference_vi`, `lstm_prediction` và `transformer_prediction`.

## Phạm vi và cách đọc

- 50 câu tiếng Anh, mỗi câu có một bản dịch LSTM và một bản dịch Transformer (100 lượt đánh giá).
- Duy trì mọi cột gốc trong bảng CSV, chỉ **thêm** các trường `reviewed_*` và ghi chú nguồn/tham chiếu. Không thay đổi đầu ra mô hình, BLEU hay `test_index`.
- Nhãn trong `reviewed_lstm_error_types` / `reviewed_transformer_error_types` là nhận định phân tích ngôn ngữ **sơ bộ**. `no_clear_error` nghĩa là chưa nhận thấy lỗi rõ ràng trong phạm vi câu và ngữ cảnh cung cấp, không bảo đảm bản dịch hoàn hảo.
- Một bản dịch có thể có nhiều lỗi; đếm theo nhãn, không cộng lại thành phần trăm 100%.

## Thống kê nhãn AI sau rà soát

| Nhãn | LSTM (trên 50) | Transformer (trên 50) |
|---|---:|---:|
| `mistranslation` | 21 | 25 |
| `omission` | 13 | 15 |
| `lexical_choice` | 11 | 9 |
| `fluency` | 11 | 11 |
| `repetition` | 2 | 4 |
| `named_entities_numbers` | 2 | 2 |
| `addition` | 0 | 1 |
| `word_order_grammar` | 0 | 2 |
| `no_clear_error` | 14 | 11 |

**So với nhãn Codex ban đầu:** 34 lượt đánh giá có tập nhãn thay đổi, trải trên 22 câu test. Việc chuyển các nhãn `word_order_grammar` sang `fluency` ở một số câu là điều chỉnh ranh giới phân loại, không đồng nghĩa chất lượng bản dịch đã thay đổi. Các số liệu chỉ mang tính mô tả trên mẫu 50 câu chọn có chủ đích.

## Một số ví dụ cần lưu ý

- **470:** *hubs* → “các trung tâm” (LSTM) tương đối chấp nhận được; → “những con dao” (Transformer) là lỗi sai nghĩa rõ.
- **580:** *so what?* → “thế nào?” (LSTM) lệch nghĩa; → “Vậy thì sao?” (Transformer) đúng.
- **587:** *but no simpler* → “không còn đơn giản nữa” (LSTM) sai ý; Transformer vẫn giữ ý không được đơn giản thêm, nhưng câu chưa tự nhiên.
- **591:** *bullet points* bị dịch thành “điểm đạn” (LSTM) và “điểm bóng rổ” (Transformer).
- **115:** *whatsoever* chỉ nhấn mạnh sự phủ định, không tạo ra ý riêng bị bỏ; cần sửa nhãn `omission` Codex đề xuất.
- **1259:** LSTM “chiếu sáng lên chế độ nô lệ” có thể được hiểu như ẩn dụ nguồn; Transformer đổi *slavery* thành “khu ổ chuột” là sai nghĩa.
- **177, 891:** Khác cách diễn đạt/viết số với tham chiếu nhưng đúng nghĩa; không được ép gán lỗi.

## Nguồn hoặc tham chiếu cần được chú thích

- **293:** Source là *across the Atlantic* (Đại Tây Dương), còn reference là “Thái Bình Dương”. Không phạt bản dịch đúng Đại Tây Dương vì khác reference.
- **408:** Source là *hundreds of thousands* (hàng trăm nghìn), reference ghi “hàng ngàn”. Hai mô hình giữ đúng lượng người ở cụm này, nhưng mắc lỗi về *protested for change*.
- **1071:** Source *March 11, 2011* là **11/3/2011**, reference ghi “tháng 11 năm 2011”. Hai mô hình đúng ngày tháng.
- **249:** Source *pushed me down stairs*, reference “đẩy tôi xuống sàn”, có khả năng sai chi tiết hành động.
- **749:** Source có cụm “We'll, they're both non-invasive.”, có thể là lỗi phiên âm của “Well, ...”; cần kiểm tra transcript gốc trước khi đánh giá nghiêm phần “Chúng ta sẽ”.

## Công việc còn lại của nhóm

1. Đối chiếu bối cảnh các câu đánh dấu `review_context_needed=yes`, nhất là 299 (MPs), 875 (slang), 1116 (khôi phục ảnh), 935 (xưng hô).
2. Người đánh giá song ngữ xác nhận hoặc sửa nhãn; nên lưu tên người review, ngày và cột adjudicated riêng, **không ghi đè nhãn AI**.
3. Chỉ khi có nhãn được nhóm xác nhận mới cập nhật bảng thống kê như kết quả đánh giá thủ công trong báo cáo chính thức.
