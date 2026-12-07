# A1 — Greedy vs Beam-5

Thực nghiệm dùng checkpoint LSTM Attention epoch 29 và Transformer 3 lớp epoch 30 trên tst2013. Mỗi cặp giữ checkpoint, dữ liệu, thứ tự, device, FP32 và batch size 1; beam 5, α=1, giới hạn M3 là độ dài source có EOS cộng 50. Timing chỉ gồm decode, đồng bộ CUDA và không tính model load, warm-up, collate, tokenize/detokenize hoặc BLEU.

## Chạy lại

Base Git lịch sử là `bc1b31d100baf0f55a49154ee785c18489f3685f`. Script thực nghiệm kiểm HEAD bằng đúng SHA này: sau khi commit A1 hoặc khi main tiến thêm, gọi script trực tiếp ở HEAD mới sẽ bị từ chối. Dùng notebook và [hướng dẫn Kaggle](A1_KAGGLE_GUIDE.md): clone base lịch sử rồi overlay source bundle đã ghim hash. Không sửa guard hoặc SHA lịch sử.

Chỉ chạy full sau khi có bằng chứng provenance thật và người dùng xác nhận. TEAM_CONFIRMED theo thông tin chuyển tiếp không phải HASH_VERIFIED. Notebook mặc định khóa full; smoke và full lưu trong thư mục khác nhau. Không âm thầm đổi precision hoặc batch size nếu OOM. Snapshot chỉ bền vững sau khi tải và kiểm tra ngoài Kaggle.

Xem [hướng dẫn tái lập và tính lại BLEU](A1_REPRODUCIBILITY.md) và [nghiệm thu](A1_VERIFICATION_REPORT.md).
