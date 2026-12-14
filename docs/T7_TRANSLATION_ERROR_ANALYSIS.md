# T7 — Phân tích lỗi dịch Anh–Việt

## 1. Mục tiêu

Chuẩn bị mẫu 50 câu có thể truy vết để người đánh giá kiểm tra chất lượng định tính của Seq2Seq BiLSTM + Luong Attention + Input Feeding và Transformer Encoder–Decoder 3 lớp. Artifact hiện là **bảng chờ đánh giá**, không phải bộ nhãn lỗi đã xác nhận. Chỉ số sentence-level BLEU được dùng để hỗ trợ đa dạng hóa mẫu, không xác nhận chất lượng ngữ nghĩa.

## 2. Nguồn dữ liệu và alignment

| Nội dung | File |
|---|---|
| Nguồn tiếng Anh V3 | `src/data/processed/test.en` |
| Tham chiếu tiếng Việt V3 | `src/data/processed/test.vi` |
| LSTM Attention, Beam 5 | `results/bleu/lstm_attention_beam5/predictions.vi` |
| Transformer 3 lớp, Beam 5 | `results/bleu/transformer3_beam5/predictions.vi` |
| Metadata BLEU | `results/bleu/lstm_attention_beam5/bleu.json`, `results/bleu/transformer3_beam5/bleu.json`, `results/bleu/bleu_summary.csv` |

Script kiểm tra mỗi luồng có 1.268 dòng, không có dòng rỗng; sau chuẩn hóa Moses/NFC, nguồn và tham chiếu từ `src/data/raw/tst2013.en/.vi` khớp chính xác với hai file V3 theo từng dòng. Do đó, `test_index` trong CSV là chỉ số 0-based của dòng trong tập test, giữ nguyên thứ tự gốc. Không có huấn luyện hoặc inference nào được chạy. Không tìm thấy script phân tích lỗi trước đó; evaluator corpus BLEU có sẵn tại `src/evaluation/bleu.py`.

Điểm corpus BLEU ghi nhận trong metadata là 29,4322 cho LSTM và 28,0519 cho Transformer (SacreBLEU 2.6.0, tokenizer 13a). Đây là điểm toàn tập, không phải kết luận từ mẫu 50 câu.

## 3. Phương pháp chọn 50 câu

Script `src/evaluation/translation_error_analysis.py` dùng seed Python `42`. Độ dài nguồn là số từ theo `split()` giống quy ước trong `src/evaluation/bleu.py`. Phân bổ cố định theo nhóm là 16 câu ≤10 từ, 17 câu 11–20 từ, 10 câu 21–30 từ và 7 câu >30 từ. Trong từng nhóm, câu được lấy ngẫu nhiên luân phiên từ bốn ô chia theo trung vị sentence-level BLEU của từng mô hình trên toàn bộ test: cả hai cao, chỉ LSTM cao, chỉ Transformer cao, cả hai thấp. Các ô điểm chỉ hỗ trợ đưa vào mẫu những trường hợp có BLEU tương đối tốt/xấu và khác biệt giữa mô hình; chúng không đại diện cho đánh giá ngữ nghĩa. Việc cố định quota dài/ngắn và chia median có thể tạo phân bố không tỷ lệ với tập test.

Sentence BLEU dùng SacreBLEU `13a`, case-sensitive, smoothing `exp`, `effective_order=True` ở cấp câu. Chỉ số này nhạy với cách diễn đạt và độ dài ngắn, nên bản dịch đúng nghĩa vẫn có thể có điểm thấp. `test_index` cho phép truy lại đầy đủ câu gốc.

## 4. Hệ thống nhãn để người đánh giá sử dụng

Một prediction có thể nhận nhiều nhãn. Chỉ ghi nhãn sau khi đối chiếu câu nguồn và ý nghĩa; diễn đạt khác reference nhưng vẫn đúng nghĩa không phải lỗi.

| Nhãn | Ý nghĩa |
|---|---|
| `omission` | Bỏ sót từ, cụm từ hoặc ý nghĩa quan trọng |
| `addition_hallucination` | Thêm thông tin không có trong nguồn |
| `mistranslation` | Chuyển tải sai nghĩa |
| `lexical_choice` | Chọn từ không phù hợp ngữ cảnh |
| `repetition` | Lặp bất thường từ hoặc cụm từ |
| `word_order_grammar` | Sai trật tự hoặc cấu trúc ngữ pháp |
| `named_entities_numbers` | Sai tên riêng, con số hoặc đơn vị |
| `fluency` | Không tự nhiên hoặc khó hiểu |

Khi chưa thể kết luận, giữ trường `error_types` rỗng, ghi lý do trong `error_notes`, đặt `needs_review=true`. Hiện cả hai cột loại lỗi đều chưa được gán; ghi chú CSV đánh dấu chưa đánh giá thủ công.

## 5. Thống kê mô tả trên mẫu

| Nhóm độ dài nguồn | Số câu |
|---|---:|
| ≤10 từ | 16 |
| 11–20 từ | 17 |
| 21–30 từ | 10 |
| >30 từ | 7 |
| **Tổng** | **50** |

Trên mẫu phân tầng này, trung bình nguồn dài 19,38 từ. Sentence-level BLEU trung bình là 28,1382 cho LSTM và 26,2262 cho Transformer; trung vị lần lượt là 25,9732 và 26,2944. Chênh lệch trung bình LSTM − Transformer là +1,9120 điểm; LSTM có điểm cao hơn ở 25 câu, Transformer ở 21 câu, hòa ở 4 câu. Đây là thống kê hỗ trợ mô tả/chọn ví dụ trên mẫu có chủ đích, không phải kiểm định suy luận và không chứng minh mô hình nào dịch đúng nghĩa hơn.

### Biểu đồ

![Phân bố câu theo độ dài](../results/analysis/t7/selected_by_length.png)

![Chênh lệch sentence-level BLEU](../results/analysis/t7/sentence_bleu_difference.png)

Không tạo biểu đồ tần suất lỗi: chưa có nhãn lỗi nào được con người xác nhận.

## 6. So sánh và ví dụ

Mẫu có 13 câu thuộc ô BLEU tương đối cao ở cả hai mô hình, 13 câu thấp ở cả hai, 12 câu chỉ LSTM cao và 12 câu chỉ Transformer cao (so với trung vị riêng của từng mô hình trên test). Các ô này chỉ mô tả sentence BLEU, không có nghĩa bản dịch là tốt/xấu về ngữ nghĩa. Báo cáo corpus cho thấy LSTM cao hơn Transformer 1,3803 BLEU trên toàn test, còn kết quả chọn mẫu được liệt kê trong CSV.

Chưa đưa ra ví dụ kèm nhận xét chất lượng vì chưa có kiểm tra ngữ nghĩa thủ công. Dùng CSV làm phiếu review: mỗi hàng có source, reference, hai predictions và `test_index`; sau khi đối chiếu, người đánh giá có thể điền nhãn, giải thích ngắn cho từng mô hình, rồi đặt `needs_review=false` khi đã hoàn tất. Chỉ sau bước đó mới tổng hợp tần suất lỗi và chọn ví dụ đã kiểm chứng cho báo cáo cuối kỳ.

## 7. Hạn chế

- Một reference có thể không bao quát mọi cách dịch hợp lệ.
- Sentence BLEU chỉ đo overlap n-gram và không đánh giá trực tiếp tính đúng nghĩa, ngữ pháp hay độ tự nhiên.
- Mẫu được phân tầng và cân bằng theo nhóm lỗi tương đối của BLEU; không dùng để ước lượng tỷ lệ lỗi của toàn test.
- Chưa có đánh giá độc lập bởi người song ngữ, hướng dẫn phân xử hoặc kiểm tra độ đồng thuận giữa người gán nhãn.
- Các nhãn lỗi có thể cùng xuất hiện; cần hướng dẫn người review ghi bằng chứng và phân biệt lỗi dịch với lựa chọn diễn đạt hợp lệ.

## 8. Kết luận và hướng cải thiện

Artifacts hiện cung cấp mẫu ổn định, có alignment đã kiểm chứng và phiếu review cho hai mô hình. Chênh lệch corpus BLEU nghiêng về LSTM, nhưng cần đánh giá thủ công trước khi kết luận về loại lỗi hoặc chất lượng ngữ nghĩa. Nhóm nên nhờ ít nhất một người thông thạo tiếng Việt/Anh gán nhãn theo taxonomy trên; nếu nguồn lực cho phép, dùng người đánh giá thứ hai cho một phần mẫu và thống nhất các trường hợp bất đồng. Sau khi có nhãn xác nhận, báo cáo tần suất theo mô hình, kèm mẫu số và ví dụ có `test_index`. Với kết quả review, có thể xem xét riêng lỗi omission/coverage, tên riêng/số liệu, độ dài câu và độ tự nhiên để định hướng cải thiện dữ liệu, decoding và regularization.

## 9. Tái lập

Từ thư mục gốc, dùng môi trường đã cài dependencies trong `requirements.txt`:

```bash
python -m src.evaluation.translation_error_analysis
```

Script chỉ đọc dữ liệu/prediction hiện có và ghi CSV cùng PNG vào `results/analysis/t7/`. Chạy lại với cùng đầu vào và seed sẽ tạo cùng các dòng CSV và biểu đồ. CSV dùng UTF-8 BOM để mở thuận tiện bằng bảng tính; `error_types` để trống và các ghi chú đánh dấu cần review.
