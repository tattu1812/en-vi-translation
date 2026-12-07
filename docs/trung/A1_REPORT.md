# A1 — Greedy so với Beam Search

## 1. Mục tiêu và cơ chế

Đánh giá thay đổi decoding từ Greedy sang Beam-5 trên hai checkpoint cụ thể khi dữ liệu, weights và môi trường giữ nguyên trong từng cặp. Greedy chọn token có xác suất lớn nhất ở mỗi bước. Beam giữ tối đa 5 giả thuyết sống; implementation M3 lưu riêng các giả thuyết đã kết thúc và xếp hạng bằng tổng log-probability chia cho độ dài lũy thừa α=1,0. Đây là quy tắc của implementation, không mặc định tương đương mọi length penalty khác.

## 2. Thiết kế và quy trình

Biến độc lập: chiến lược giải mã. Biến phụ thuộc: corpus BLEU, BLEU theo nhóm độ dài và thời gian inference. Trong từng cặp giữ checkpoint, 1.268 câu tst2013 V3, tokenizer BPE chung 8.000, thứ tự, batch 1, FP32, T4, α=1 và giới hạn `src_lengths + 50`; DataLoader thêm EOS vào source length. LSTM attention checkpoint epoch 29; Transformer 3 lớp epoch 30. Bốn cấu hình, 5.072 lượt dịch. GPU Tesla T4, driver 580.178.04, PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13.16; cùng GPU UUID trong tất cả snapshot. Một lượt đo mỗi cấu hình.

Timing chỉ gồm decode; model load, warm-up, tokenize, batch collation, detokenize và BLEU bị loại. Có một batch warm-up/cấu hình và đồng bộ CUDA. Thời gian/câu là tổng thời gian chia số câu với batch 1, không phải phép đo latency độc lập. Corpus BLEU dùng SacreBLEU 2.6.0; signature `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`. Nhóm độ dài dùng số từ source tách bằng whitespace. Xem [nghiệm thu](A1_VERIFICATION_REPORT.md) và [tái lập](A1_REPRODUCIBILITY.md).

## 3. Kết quả

| Model | Strategy | BLEU | Decode (s) | Sentences/s | Mean (ms/câu) | GPU allocated (MiB) | BP |
|---|---|---:|---:|---:|---:|---:|---:|
| LSTM Attention | Greedy | 27.9145 | 43.0808 | 29.4331 | 33.975 | 173.79 | 0.96475 |
| LSTM Attention | Beam-5 | 29.4322 | 158.7887 | 7.9855 | 125.228 | 173.79 | 0.97423 |
| Transformer 3 lớp | Greedy | 27.3332 | 121.1478 | 10.4666 | 95.542 | 93.91 | 0.95683 |
| Transformer 3 lớp | Beam-5 | 28.0519 | 456.7386 | 2.7762 | 360.204 | 147.45 | 0.96411 |

LSTM Beam − Greedy = +1.5177 điểm, tương đối 5.44%; thời gian gấp 3.69 lần. Transformer: Δ +0.7187, tương đối 2.63%; thời gian gấp 3.77 lần. Đây là kết quả của hai checkpoint này, không khẳng định xếp hạng kiến trúc nói chung.

Tổng số từ hypothesis/reference theo tokenizer BLEU: LSTM Greedy 32549/33717, Beam 32859/33717; Transformer Greedy 32292/33717, Beam 32528/33717. BP tăng trong hai cặp, nhưng không chứng minh nguyên nhân của chênh lệch BLEU.

## 4. Theo độ dài nguồn

| Model | Nhóm từ nguồn | Số câu | Greedy BLEU | Beam-5 BLEU | Δ Beam − Greedy |
|---|---|---:|---:|---:|---:|
| lstm | ≤10 | 406 | 30.2552 | 30.7375 | +0.4823 |
| lstm | 11–20 | 443 | 28.4973 | 30.4489 | +1.9516 |
| lstm | 21–30 | 247 | 27.4192 | 29.5868 | +2.1676 |
| lstm | >30 | 172 | 26.9372 | 27.8355 | +0.8983 |
| transformer | ≤10 | 406 | 28.3699 | 28.9588 | +0.5889 |
| transformer | 11–20 | 443 | 28.3935 | 29.1958 | +0.8023 |
| transformer | 21–30 | 247 | 27.0212 | 27.5276 | +0.5064 |
| transformer | >30 | 172 | 26.1953 | 27.0369 | +0.8416 |

Trong LSTM, mức tăng lớn nhất thuộc nhóm 21–30 từ, nhỏ nhất ≤10; trong Transformer lớn nhất >30, nhỏ nhất 21–30. Đây là quan sát theo nhóm, không chứng minh quan hệ nhân quả. Không tính BLEU tổng bằng trung bình BLEU nhóm.

## 5. Kiểm tra bootstrap bổ sung

Resample có ghép cặp ở cấp câu, 1.000 mẫu, seed 42; mỗi mẫu tính lại corpus BLEU Beam − Greedy. Khoảng tin cậy percentile 95%: LSTM [1.070, 1.974], Transformer [0.407, 1.067]. Cả hai khoảng không chứa 0, hỗ trợ chênh lệch dương trong thiết kế bootstrap này; đây là phân tích bổ sung, không phải p-value hay thí nghiệm lặp seed huấn luyện.

## 6. Ví dụ định tính

ID tính từ 1 theo thứ tự test. Ví dụ được chọn để bao gồm cải thiện, suy giảm, giống nhau và câu dài; nhận xét là phân tích thủ công, không phải đánh giá con người có hệ thống.

- LSTM — câu 96: Beam giữ tên Remi và đúng quan hệ “biết”; Greedy đổi thành lời mệnh lệnh.
- LSTM — câu 247: Beam bỏ “của tôi”; Greedy giữ thông tin này.
- LSTM — câu 1064: Beam bỏ toàn bộ câu hỏi thứ hai; Greedy cũng dịch thiếu ý “tôi tìm ai khác cho bạn”.
- LSTM — câu 643: Câu dài: Beam dừng sớm và bỏ phần lớn nội dung; Greedy có lặp và nhiều lỗi, nên không xem là bản dịch tốt.
- LSTM — câu 574: Hai chiến lược cho cùng một câu dài; bản dịch vẫn có lặp “cảm giác tôi cảm thấy”.
- TRANSFORMER — câu 230: Beam diễn đạt “được bảo vệ” gần reference hơn.
- TRANSFORMER — câu 519: Beam thêm ý “biến nó thành”, còn Greedy cũng nhầm người cách mạng với cuộc cách mạng.
- TRANSFORMER — câu 1224: Beam giữ “đứa trẻ”; Greedy thêm thông tin giới tính không có trong nguồn.

Bản nghiệm thu ngoài Git giữ đầy đủ EN/reference/prediction cho tám ví dụ. Chưa đưa nguyên văn vào file dự kiến commit khi quyền chia sẻ chưa được xác nhận.

## 7. Biểu đồ và giới hạn

Các hình tạo sau nghiệm thu từ summary thật: [BLEU](figures/a1/corpus_bleu.png), [thời gian](figures/a1/decode_time.png), [theo độ dài](figures/a1/bleu_by_length.png), [chất lượng–tốc độ](figures/a1/quality_speed.png); mỗi hình có PDF vector cùng tên. Artifact Kaggle gốc được giữ nguyên bên ngoài repository.

Chỉ hai checkpoint, beam 1 và 5, α cố định, FP32, batch 1, một T4 và một lượt timing; tốc độ không khái quát cho GPU hoặc thuật toán khác. Provenance training là TEAM_CONFIRMED theo thông tin người dùng chuyển tiếp, không có hash training để xác nhận. BLEU không thay thế đánh giá con người. Prediction text không chứa token IDs, vì vậy không xác minh độc lập được EOS từng câu hay giới hạn độ dài từng câu; EOS rate trong stats là do script ghi.

## 8. Tài liệu tham khảo

- Papineni et al. (2002), [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/).
- Post (2018), [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/).
- Koehn (2004), [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/).
