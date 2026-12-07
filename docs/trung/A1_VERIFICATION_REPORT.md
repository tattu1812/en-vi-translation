# Nghiệm thu kỹ thuật A1

- ZIP sau Cell 16: 725.047 bytes, SHA-256 `ce30824ac7c669324f736ba75f0053ea019967c41fca5eb4b9f0472c35d1af19`; CRC PASS, 35 file, 34/34 checksum khớp, không có file ngoài manifest. Năm ZIP khác CRC/checksum PASS; prediction, evaluation, stats và completion marker sẵn có ở mỗi snapshot khớp bản cuối. `A1_full_results.zip` và `A1_snapshot_04_pre_figures.zip` trùng byte.
- Cả bốn 1.268 dòng, không có prediction rỗng; script ghi EOS rate 100%. Không có token ID cho từng câu, do đó EOS và giới hạn source+50 không thể kiểm lại độc lập từ text.
- Raw SHA-256 của test.en, test.vi và tokenizer khớp manifest trên checkout LF. Hash checkpoint và script khớp inventory và source local. Bốn stage cùng snapshot identity Tesla T4 / GPU UUID / driver 580.178.04 / PyTorch 2.11.0+cu130 / FP32 / batch 1. Timing kiểm tra theo code và metadata; không thể quan sát lại lịch sử đồng bộ CUDA từ artifact.
- SacreBLEU 2.6.0: 4 điểm tổng và 16 điểm nhóm đều khớp đến 4 chữ số, count và signature khớp; tolerance 0,0001 BLEU vì artifact lưu 4 chữ số thập phân. Kiểm tra length/BP và summary CSV/JSON/marker PASS. CSV/JSON đầy đủ nằm trong thư mục nghiệm thu bên ngoài Git.
- Paired bootstrap 1.000, seed 42: khoảng 95% LSTM [1.070, 1.974]; Transformer [0.407, 1.067]. Phần đuôi bootstrap không phải p-value.
- Notebook local đã đồng bộ cell hỗ trợ ZIP hoặc thư mục giải nén, giữ mặc định full=False; file notebook đã chạy và output được lưu riêng. ZIP gốc không còn trên Kaggle thì không thể xác minh trực tiếp hash của ZIP, nhưng từng source file được kiểm hash đã ghim. TEAM_CONFIRMED do người dùng chuyển tiếp, không phải HASH_VERIFIED.

## Đối chiếu main sau thực nghiệm

Khi chuẩn bị bàn giao, `origin/main` đã tiến từ `bc1b31d100baf0f55a49154ee785c18489f3685f` đến `a4048d1e8a4d57eeae989fc417c831f4bbdc9683`: bổ sung `src/evaluate.py`, test BLEU, kết quả BLEU và tokenizer; không thay DataLoader, model, decoding hay `src/evaluation/bleu.py` tại base. Bốn file prediction tương ứng trên main khớp SHA-256 từng byte với A1 và các điểm BLEU trùng. Không có tên file A1 dự kiến thêm trùng file được thêm upstream.

Thời gian trong `results/bleu/bleu_summary.csv` của main khác thời gian Kaggle A1 tại đây. Đây là phép đo riêng: `src/evaluate.py` dùng pipeline và phạm vi đo khác, mặc định batch size 16; metadata công bố không xác nhận batch size thực tế của lượt chạy đó. Không trộn, suy ra hay thay thế timing của hai benchmark. SHA `bc1b31d...` trong artifact tiếp tục là base **lịch sử**, không phải khẳng định main hiện tại.
