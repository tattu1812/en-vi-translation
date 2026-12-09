# Trực quan hóa decoder attention

Nguồn trọng số là checkpoint đã strict-load, không NaN/Inf; CPU FP32, `eval()`, `inference_mode()`, batch 1, M3 beam 5/α=1. Hypothesis là token IDs thực sự của beam cuối; replay target input `[BOS] + hypothesis[:-1]`, nên hàng t dự đoán token hypothesis[t]. Không dùng reference làm target và không lấy beam bị loại. Cả sáu bản dịch khớp text prediction A1.

Giữ source EOS và target EOS (nếu sinh ra); BOS chỉ là input decoder. Không cắt hoặc chuẩn hóa lại trọng số. X là source SentencePiece, Y là generated SentencePiece. Ở Transformer lấy cross-attention lớp decoder cuối `[4,T,S]`, mean là trung bình số học theo heads; bốn head cùng một thang màu trong mỗi câu. Trong hình so sánh, hai target có độ dài riêng, không nội suy hay padding giả.

Chọn xác định câu đầu tiên thỏa điều kiện số từ whitespace và cap token source: ngắn 6–10 từ / ≤22 token, trung bình 11–15 / ≤35, dài 31–34 / ≤65; token source gồm EOS. Các ID (1-based) lần lượt 15, 6, 3. Đây là lựa chọn có thể tái lập, không dựa vào chất lượng bản dịch.

| Nhóm / ID | LSTM T×S | Transformer H×T×S | Mean attention source EOS LSTM / Transformer |
|---|---|---|---|
| short / 15 | [20, 18] | [4, 19, 18] | 0.562 / 0.018 |
| medium / 6 | [19, 17] | [4, 21, 17] | 0.632 / 0.029 |
| long / 3 | [54, 47] | [4, 53, 47] | 0.564 / 0.007 |

Trong ba ví dụ, ma trận LSTM có cột source EOS khá nổi bật; head trung bình Transformer nhìn chung thể hiện các vùng khác. Với câu dài, hai hypothesis có chiều dài khác, LSTM bỏ sót một mục trong danh sách nguồn mà Transformer giữ lại; sự khác biệt không chứng minh attention là nguyên nhân. Ở câu ngắn, cách dịch động từ của Transformer chưa tự nhiên; ở câu trung bình, cả hai bản có chỗ diễn đạt lặp. Đây chỉ là quan sát định tính trên ba câu, không phải tỷ lệ lỗi. Các head có vùng tập trung khác nhau, nhưng không gán chức năng ngữ pháp chỉ từ ba câu. Attention không phải alignment chuẩn hay lời giải thích nhân quả. Giá trị EOS mean là trung bình cột EOS trên các bước sinh, gồm cả bước EOS; không suy ra chất lượng từ độ tập trung.

### Mô tả riêng từng head Transformer

Bảng tính trực tiếp từ tensor `[4,T,S]`: `max` là trung bình trọng số lớn nhất mỗi hàng, entropy tính theo log tự nhiên rồi lấy trung bình theo các bước sinh, `EOS` là trung bình cột EOS. Chỉ so sánh trong cùng câu vì số token nguồn khác nhau; số càng tập trung không đồng nghĩa dịch tốt hơn.

| Câu / ID | Head | max | Entropy | EOS |
|---|---:|---:|---:|---:|
| Ngắn / 15 | 1 | 0.705 | 0.908 | 0.032 |
| Ngắn / 15 | 2 | 0.604 | 1.174 | 0.018 |
| Ngắn / 15 | 3 | 0.632 | 1.056 | 0.012 |
| Ngắn / 15 | 4 | 0.729 | 0.778 | 0.011 |
| Trung bình / 6 | 1 | 0.727 | 0.730 | 0.033 |
| Trung bình / 6 | 2 | 0.661 | 0.937 | 0.035 |
| Trung bình / 6 | 3 | 0.677 | 0.943 | 0.028 |
| Trung bình / 6 | 4 | 0.700 | 0.852 | 0.021 |
| Dài / 3 | 1 | 0.758 | 0.730 | 0.006 |
| Dài / 3 | 2 | 0.671 | 0.953 | 0.008 |
| Dài / 3 | 3 | 0.710 | 0.903 | 0.005 |
| Dài / 3 | 4 | 0.695 | 0.876 | 0.008 |

Head 4 tập trung nhất theo max ở câu ngắn, trong khi head 1 cao nhất ở hai câu còn lại; head 2 có max thấp nhất trong cả ba. Phép trung bình bốn head làm mờ những khác biệt này.

Đã kiểm shapes, hữu hạn, không âm, tổng hàng, sự xác định trong eval, head-mean và so sánh forward/replay từng decode_step (sai số tối đa < 2e-5). Batch thực tế 1 không có padding; kiểm mask bằng test synthetic. Hình và token chứa nội dung test được lưu ngoài Git để chủ sở hữu duyệt quyền chia sẻ. Không thực hiện phân tích lỗi 50 câu của proposal.

Tham khảo: Luong et al. (2015), https://aclanthology.org/D15-1166/ ; Vaswani et al. (2017), https://arxiv.org/abs/1706.03762 ; Jain & Wallace (2019), https://aclanthology.org/N19-1357/ .

## Kiểm tra sâu source EOS

Tokenizer V3 xác nhận PAD=0, BOS=2, EOS=3. Với ba ví dụ, source có một EOS ở vị trí cuối, không padding/BOS trong source hoặc target hypothesis đã lưu; source IDs và target IDs khớp cả metadata lẫn nhãn SentencePiece. Batch thực là 1; source length bao gồm EOS. Encode kiểm tra mask bool bằng `src_ids == PAD` và sequence length; encoder dùng packed sequence. Luong general tính score từ decoder query và projected encoder memory, mask PAD bằng `-inf`, softmax theo chiều source; decoder khởi tạo state qua bridge rồi cập nhật hidden, cell và input feeding. Test synthetic xác nhận xác suất PAD bằng 0.

Replay lấy input `[BOS] + hypothesis[:-1]`; mỗi hàng dự đoán token tương ứng, gồm target EOS nếu sinh ra. Ba hypothesis khớp A1. So sánh với gọi độc lập từng `decode_step`: sai số LSTM bằng 0, Transformer tối đa 1,35e-6. Đây là xác minh implementation hiện tại và tensor đã lưu; không phải kiểm chứng mọi câu.

| ID LSTM | Mean gồm target EOS | Mean bỏ target EOS | Max | Median | Tỷ lệ EOS là argmax | Mean mass nguồn ngoài EOS |
|---|---:|---:|---:|---:|---:|---:|
| 15 | 0,5616 | 0,5511 | 0,7602 | 0,5252 | 1,0000 | 0,4384 |
| 6 | 0,6318 | 0,6142 | 0,9484 | 0,5877 | 1,0000 | 0,3682 |
| 3 | 0,5642 | 0,5574 | 0,9248 | 0,5294 | 0,9815 | 0,4358 |

Mean là trung bình cột source EOS trên các bước sinh, không renormalize; phiên bản loại target EOS bỏ hàng có target ID 3. Mass ngoài EOS là tổng các cột nguồn còn lại trước khi lấy trung bình. Số liệu từng bước và Transformer head mean nằm trong artifact local `eos_attention_statistics.json`. Đây là hành vi được đo trên ba câu của checkpoint, không tự động là lỗi hay bằng chứng nhân quả cho lỗi dịch. Ba câu chỉ minh họa, không đại diện toàn test set.

Ba biểu đồ grid từng head được vẽ lại từ tensor đã lưu, bổ sung nhãn trục và tăng cỡ chữ; không chạy inference hay thay trọng số. Các hình câu dài nên xem ở kích thước đầy đủ hoặc zoom PDF. Quyền xuất bản heatmaps và metadata token vẫn PENDING.

## Bộ hình position-only cho repository

Repository có chín cặp hình chỉ dùng vị trí nguồn `S1`, `S2`, …, `EOS` và vị trí target `T1`, `T2`, …, `EOS`. Đây là bản hạn chế thông tin, không hiển thị token text hoặc token IDs; các bản đầy đủ vẫn giữ local và chờ nhóm duyệt chia sẻ. Trọng số và thứ tự giữ nguyên, `interpolation='nearest'`, không renormalize. Transformer mean là trung bình bốn head lớp decoder cuối. Từng mô hình có chuỗi target riêng nên cùng số T không đảm bảo cùng token.

| Ví dụ | LSTM | Transformer mean | Transformer bốn head |
|---|---|---|---|
| Ngắn / 15 | [PNG](figures/attention_positions/lstm_short_mean.png) | [PNG](figures/attention_positions/transformer_short_mean.png) | [PNG](figures/attention_positions/transformer_short_heads.png) |
| Trung bình / 6 | [PNG](figures/attention_positions/lstm_medium_mean.png) | [PNG](figures/attention_positions/transformer_medium_mean.png) | [PNG](figures/attention_positions/transformer_medium_heads.png) |
| Dài / 3 | [PNG](figures/attention_positions/lstm_long_mean.png) | [PNG](figures/attention_positions/transformer_long_mean.png) | [PNG](figures/attention_positions/transformer_long_heads.png) |

Mỗi hình có PDF vector cùng tên. Sinh lại từ NPZ riêng tư bằng `src.evaluation.render_position_attention`; script chỉ ghi hình, không ghi IDs hoặc metadata token vào repository.
