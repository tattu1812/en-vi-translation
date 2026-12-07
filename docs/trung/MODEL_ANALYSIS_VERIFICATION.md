# Kiểm chứng model analysis

- Source `113cccf8f565adacc0e921e73da7e07bab906c7c`, A1 lịch sử `bc1b31d...`.
- Strict load + tensor finite: LSTM `c2f9b4e1c385cfef0962d1b0a79c4c89aa9eb0020c2ce458db90ef547d78111f`, epoch 29; Transformer `df423866cb83336bc1336dd406d1213c494995472fb4834ebfd609d3f7851d25`, epoch 30.
- Sáu prediction khớp A1, 3×(LSTM + 4 head Transformer); attention row sum tối đa sai số 3.6e-07. Forward vs từng decode_step sai số tối đa 1.3e-06; padding mask synthetic PASS.
- CPU test chọn lọc: 51 passed, 2 subtests; không chạy module Transformer synthetic overfit.
- CLI so sánh sau khi thêm xác minh hash đầu vào tạo `comparison.json` giống byte với kết quả trước đó; chạy thử thiếu log LSTM trả `NOT_AVAILABLE` và vẫn hoàn thành.
- Đã mở kiểm tra 32 PNG bằng PIL, DPI và nonblank; 32 PDF đọc được bằng pdfinfo. Đã xem trực tiếp toàn bộ 32 cặp PNG/PDF qua bản render; hình dài cần zoom để đọc nhãn token.
- Training GPU model NOT_VERIFIED và peak training GPU memory NOT_AVAILABLE; provenance training TEAM_CONFIRMED do người dùng chuyển tiếp, không phải training hash verified.

## Nghiệm thu bổ sung

Đã trực tiếp xem từng cặp PNG/PDF (PDF được render), so sánh hiển thị. Ba grid từng head bản cũ thiếu nhãn trục và chữ nhỏ; vẽ lại từ NPZ, rồi xem lại PNG/PDF. Dữ liệu nguyên và grid cũ vẫn được giữ local. Bản vẽ cuối có 32 cặp; câu dài cần zoom để đọc token. Biên bản từng hình: `figure_visual_review.json` trong thư mục verification local.

EOS: tokenizer/labels/IDs, vị trí EOS, shapes, giả định batch không padding, source mask, source softmax, state, BOS/EOS và hypothesis được đối chiếu; forward vs step đã kiểm tra trước đó. Statistics mỗi bước trong `eos_attention_statistics.json`. Không kết luận quan hệ nhân quả.

CPU regression sau bổ sung position-only: 61 passed, 2 subtests (bao gồm kiểm tra EOS, PNG/PDF export, position labels và nguyên vẹn tensor khi vẽ); không train, GPU hay full inference. Training GPU model NOT_VERIFIED; peak training GPU memory NOT_AVAILABLE.

Thông tin nhóm cung cấp: training platform Google Colab **TEAM_REPORTED**. Log GPU lịch sử bổ sung không tồn tại; giới hạn training vẫn PARTIAL. Đã xem trực tiếp cả chín cặp PNG/PDF position-only, kiểm tra PNG metadata và text trích xuất PDF, không thấy token text; dùng tensor đã kiểm tra, không sửa weights. Bản đầy đủ chỉ lưu local chờ duyệt.
