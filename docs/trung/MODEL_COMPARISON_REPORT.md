# So sánh LSTM Attention và Transformer

## Mục tiêu, nguồn và tiêu chí

So sánh hai checkpoint chính thức, ưu tiên Beam-5 trên cùng tst2013 V3, 1.268 câu, cùng SentencePiece BPE 8.000, α=1, source token length gồm EOS + 50; SacreBLEU 2.6.0 và benchmark A1 trên cùng Tesla T4, FP32, batch 1. Số liệu đọc từ artifact A1 được nghiệm thu; không chạy lại full inference. Source hiện tại `113cccf8f565adacc0e921e73da7e07bab906c7c`; base lịch sử A1 `bc1b31d100baf0f55a49154ee785c18489f3685f`.

| Yêu cầu proposal | Sản phẩm | Nguồn | Nghiệm thu |
|---|---|---|---|
| Corpus/group BLEU | Bảng, biểu đồ | A1 evaluation JSON và prediction | PASS, đã tính lại |
| Tham số | Bảng | Strict-load checkpoint, code | PASS |
| Thời gian epoch và tới best | Bảng/curves | metrics.csv, run_info.json | Có số liệu; fairness UNKNOWN |
| Peak training GPU memory | Báo cáo thiếu | Training logs | NOT_AVAILABLE |
| Attention LSTM | Ba heatmap | Beam hypothesis rồi replay | PASS |
| Transformer last-layer mean + heads | Ba mean, 12 head, 3 bảng 2×2 | Beam hypothesis rồi replay | PASS |

## Kiến trúc và cấu hình thực tế

| Thành phần | LSTM Attention | Transformer |
|---|---|---|
| Encoder/decoder | BiLSTM 2 lớp 512 mỗi chiều; decoder LSTM 2 lớp 512 | 3 encoder + 3 decoder layers, d_model 512 |
| Attention | Luong general + input feeding | 4-head self-attention và decoder cross-attention |
| Khác | Bridge chiếu 1024→512 | d_ff=1024, sinusoidal position, residual, post-layer normalization |
| Embedding/output | Joint 8.000, 512, shared + tied output | Joint 8.000, 512, shared + tied output |
| Dropout | 0,3 | 0,3 |
| Tham số trainable | 23,267,648 | 19,867,648 |
| Dung lượng best.pt | 93,079,926 bytes | 79,514,817 bytes |

LSTM xử lý tuần tự theo token, cross-attention mỗi bước theo độ dài nguồn. Transformer có self-attention bậc hai theo chiều dài chuỗi trong full sequence; implementation `decode_step` tính lại toàn prefix và không KV-cache. Đây là yếu tố có thể ảnh hưởng thời gian, không phải bằng chứng duy nhất gây chênh lệch benchmark. Độ phức tạp lý thuyết không thay thế đo thực tế.

## BLEU và inference

| Model/decoding | BLEU | Decode s | Câu/s | ms/câu | GPU peak allocated MiB | BP | Hyp/ref length |
|---|---:|---:|---:|---:|---:|---:|---|
| lstm_greedy | 27.9145 | 43.0808 | 29.4331 | 33.975 | 173.79 | 0.96475 | 32549/33717 |
| lstm_beam5 | 29.4322 | 158.7887 | 7.9855 | 125.228 | 173.79 | 0.97423 | 32859/33717 |
| transformer_greedy | 27.3332 | 121.1478 | 10.4666 | 95.542 | 93.91 | 0.95683 | 32292/33717 |
| transformer_beam5 | 28.0519 | 456.7386 | 2.7762 | 360.204 | 147.45 | 0.96411 | 32528/33717 |

| Nhóm số từ nguồn | Số câu | LSTM Beam-5 | Transformer Beam-5 | Δ LSTM − Transformer |
|---|---:|---:|---:|---:|
| ≤10 | 406 | 30.7375 | 28.9588 | +1.7787 |
| 11–20 | 443 | 30.4489 | 29.1958 | +1.2531 |
| 21–30 | 247 | 29.5868 | 27.5276 | +2.0592 |
| >30 | 172 | 27.8355 | 27.0369 | +0.7986 |

LSTM Beam-5 cao hơn Transformer Beam-5 1.3803 điểm trên hai checkpoint này. Paired bootstrap trực tiếp giữa hai mô hình, 1.000 mẫu có ghép cặp, seed 42: CI percentile 95% [0.793, 1.965]; không gọi tail fraction là p-value. Thời gian A1 chỉ gồm decode với CUDA synchronize; không trộn timing ở pipeline main khác. Một lần đo không chứng minh LSTM luôn nhanh hơn hoặc tốt hơn.

## Huấn luyện

| Model | Epoch | Best epoch | Best validation loss | Mean epoch s | Tới best s | Tổng s | GPU training | Peak training memory |
|---|---:|---:|---:|---:|---:|---:|---|---|
| lstm | 30 | 29 | 2.264667 | 1041.17 | 30191.65 | 31235.25 | CUDA; model UNKNOWN | NOT_AVAILABLE |
| transformer | 30 | 30 | 2.252816 | 197.07 | 5911.95 | 5911.95 | CUDA; model UNKNOWN | NOT_AVAILABLE |

Hai mô hình đều log batch 64, AMP và device CUDA; tên GPU và peak allocated/reserved training memory không có trong artifacts. Do chưa xác minh GPU môi trường huấn luyện và cấu hình optimizer/LR khác nhau, không diễn giải thời gian như so sánh tốc độ công bằng. Không lấy inference memory thay thế training memory. Số liệu epoch là từ metrics.csv; total và best time từ run_info.json. Nhóm cho biết không còn log GPU bổ sung.

## Giới hạn

Proposal kỳ vọng Transformer BLEU cao hơn, nhưng kết quả checkpoint nhóm cho chiều ngược lại. Dữ liệu, cỡ model và cấu hình có thể là giả thuyết, không phải nguyên nhân đã chứng minh. Chỉ hai checkpoint, một seed, Beam 5 và một lượt timing; provenance training TEAM_CONFIRMED qua người dùng, không phải HASH_VERIFIED. BLEU không thay thế đánh giá con người. Các hình và artifact có chứa câu test/nhãn subword chỉ lưu local chờ duyệt chia sẻ.

## Bổ sung kiểm tra training và thời gian

| Metric | LSTM | Transformer |
|---|---:|---:|
| Train loss tại best epoch | 1,86676 | 2,14807 |
| Train loss epoch cuối | 1,85425 | 2,14807 |
| Validation loss epoch cuối | 2,26807 | 2,25282 |
| Trung vị epoch, giây | 1.042,45 | 196,05 |
| Tổng các epoch theo CSV làm tròn, giây | 31.235,2 | 5.912,1 |
| Tổng theo run_info, giây | 31.235,2506 | 5.911,9468 |

Theo `src/train.py` ở source đang audit, đồng hồ mỗi epoch bao gồm train epoch và validation, dừng trước khi lưu checkpoint/ghi log; elapsed là tổng thời lượng đó được cộng dồn và phục hồi khi resume. Do đó `total_train_time_s` và `time_to_best_s` không phải wall-clock toàn quy trình, không bao gồm startup, checkpoint I/O hay khoảng ngừng giữa các phiên. `epoch_time_s` trong CSV làm tròn 0,1 giây nên tổng CSV hơi khác run_info. Mã training thực tế tại thời điểm chạy chưa có hash để xác minh tuyệt đối; đây là đối chiếu với implementation hiện có.

Logs: batch 64, AMP, dropout 0,3, label smoothing 0,1, seed 42. Theo implementation hiện tại, cả hai dùng Adam: LSTM LR 0,001, beta (0,9; 0,999), constant; Transformer LR 0,0005, beta (0,9; 0,98), warmup 2.000 bước và inverse-square-root schedule. GPU model **NOT_VERIFIED**, peak training GPU memory **NOT_AVAILABLE**. Hai nguồn này phải được xác nhận cho từng run; thời gian và hyperparameter chưa chứng minh hai môi trường tương đương.

Quan sát: log Transformer có epoch ngắn hơn còn benchmark A1 decode chậm hơn. Giả thuyết hợp lý là teacher-forced Transformer tận dụng song song vị trí target khi train trong khi LSTM decoder tuần tự; khi decode, `Transformer.decode_step` trong source hiện tại tính lại toàn prefix, không KV cache. Các khác biệt implementation, phần cứng training chưa xác minh, cấu hình và chi phí khác đều có thể ảnh hưởng; chưa có profiling hay phép thử kiểm soát để xác định nguyên nhân.

Các biểu đồ tổng hợp không chứa văn bản câu: [BLEU](figures/model_comparison/beam_bleu.png), [BLEU theo độ dài](figures/model_comparison/bleu_by_length.png), [thời gian decode](figures/model_comparison/decode_time.png), [tham số](figures/model_comparison/parameters.png), [loss](figures/model_comparison/training_loss.png), [thời lượng epoch](figures/model_comparison/epoch_time.png).

Nhóm thông báo hai mô hình đã được train trên **Google Colab (TEAM_REPORTED)**. Phiên đã kết thúc và không có thêm log GPU lịch sử; training GPU model **NOT_VERIFIED**, peak training GPU memory **NOT_AVAILABLE**, nên `MODEL_COMPARISON_TRAINING = PARTIAL`. Không suy ra GPU train từ benchmark inference và không quy toàn bộ khác biệt thời gian cho kiến trúc.
