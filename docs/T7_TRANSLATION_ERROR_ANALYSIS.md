# T7 — Phân tích lỗi dịch Anh–Việt

## 1. Mục tiêu phân tích

Nhóm lựa chọn 50 câu từ tập test để phân tích bản dịch của Seq2Seq BiLSTM với Luong Attention và Input Feeding, cùng Transformer Encoder–Decoder 3 lớp. Các bản dịch được đối chiếu với câu nguồn và bản dịch tham chiếu. Kết quả được tổng hợp theo từng loại lỗi và nhóm độ dài câu nhằm mô tả những điểm mạnh, hạn chế có thể quan sát trong mẫu.

Các nhãn lỗi hiện là **đề xuất sơ bộ có hỗ trợ AI, chưa được nhóm xác nhận độc lập**. Chúng không phải kết quả đánh giá thủ công và không đại diện cho tỷ lệ lỗi trên toàn bộ tập test.

## 2. Dữ liệu và phương pháp chọn mẫu

Thí nghiệm sử dụng IWSLT15 English–Vietnamese V3, SentencePiece BPE 8.000 token và tập test `tst2013` gồm 1.268 câu. Các file đầu vào là:

| Nội dung | Đường dẫn |
|---|---|
| Source EN | `src/data/processed/test.en` |
| Reference VI | `src/data/processed/test.vi` |
| LSTM Attention, Beam 5 | `results/bleu/lstm_attention_beam5/predictions.vi` |
| Transformer 3 lớp, Beam 5 | `results/bleu/transformer3_beam5/predictions.vi` |

Mẫu có quota 16 câu ≤10 từ, 17 câu 11–20 từ, 10 câu 21–30 từ và 7 câu >30 từ. Trong mỗi nhóm, việc chọn luân phiên qua bốn ô sentence-level BLEU tương đối cao/thấp của hai mô hình, dùng seed 42. Sentence-level BLEU chỉ hỗ trợ lấy mẫu đa dạng, không được dùng như bằng chứng duy nhất về chất lượng ngữ nghĩa.

CSV mẫu là [t7_translation_error_analysis.csv](../results/analysis/t7/t7_translation_error_analysis.csv). `test_index` là chỉ số 0-based để truy vết về dòng gốc. Kiểm tra xác nhận 50 index duy nhất và source, reference, prediction cùng sentence BLEU không đổi trong các bảng chú giải.

![Phân bố mẫu phân tích theo độ dài](../results/analysis/t7/sample_length_distribution.png)

![Chênh lệch sentence-level BLEU trong mẫu](../results/analysis/t7/sentence_bleu_difference.png)

## 3. Tiêu chí phân loại lỗi

Một bản dịch có thể nhận nhiều nhãn. Khác biệt với reference không tự động được xem là lỗi nếu prediction vẫn giữ đúng nghĩa source.

| Nhãn | Tiêu chí |
|---|---|
| `omission` | Bỏ sót thông tin quan trọng |
| `addition` | Thêm thông tin không có trong source |
| `mistranslation` | Chuyển tải sai nghĩa |
| `lexical_choice` | Chọn từ chưa phù hợp ngữ cảnh |
| `repetition` | Lặp bất thường từ hoặc cụm từ |
| `word_order_grammar` | Sai trật tự từ hoặc cấu trúc ngữ pháp |
| `named_entities_numbers` | Sai tên riêng, con số hoặc đơn vị |
| `fluency` | Diễn đạt thiếu tự nhiên hoặc khó hiểu |
| `no_clear_error` | Chưa thấy lỗi rõ trong ngữ cảnh hiện có |

Mỗi nhãn được ghi cùng bằng chứng trong CSV. Nếu cần thêm ngữ cảnh, trạng thái được lưu riêng trong `needs_context_review`; reference/source có vấn đề được ghi ở `reference_source_issue`.

## 4. Quy trình phân tích và trạng thái xác nhận nhãn

Nhóm lưu bộ chú giải ban đầu trong `t7_error_annotations_initial.csv`, bảng sau rà soát độc lập trong `t7_error_annotations_reviewed.csv`, và bảng tổng hợp trong `t7_error_annotations.csv`. Tên cột dùng `initial_*` và `*_reviewed_*` để phân biệt hai bộ nhãn; bằng chứng, độ tin cậy, trạng thái cần ngữ cảnh và provenance được giữ lại.

Tập nhãn thay đổi ở 34/100 prediction (19 LSTM, 15 Transformer), trên 22/50 câu. Tính theo từng nhãn có 59 lần thêm hoặc bỏ. Một phần thay đổi liên quan đến đánh giá lại nghĩa; một phần điều chỉnh ranh giới giữa fluency và word order/grammar. Tất cả nhãn reviewed vẫn có trạng thái provisional và provenance cho biết chúng chưa được người đánh giá xác nhận.

## 5. Kết quả thống kê

Các thống kê được tính trực tiếp từ CSV đã rà soát. Mẫu số là 50 prediction mỗi mô hình. Vì nhãn đa trị, tổng tỷ lệ có thể vượt 100%.

| Loại lỗi | LSTM n | LSTM % | Transformer n | Transformer % |
|---|---:|---:|---:|---:|
| `mistranslation` | 21 | 42% | 25 | 50% |
| `omission` | 13 | 26% | 15 | 30% |
| `lexical_choice` | 11 | 22% | 9 | 18% |
| `fluency` | 11 | 22% | 11 | 22% |
| `repetition` | 2 | 4% | 4 | 8% |
| `named_entities_numbers` | 2 | 4% | 2 | 4% |
| `addition` | 0 | 0% | 1 | 2% |
| `word_order_grammar` | 0 | 0% | 2 | 4% |
| `no_clear_error` | 14 | 28% | 11 | 22% |

Mistranslation là nhãn có tần suất cao nhất ở cả hai mô hình. Trên cùng câu, hai mô hình cùng nhận nhãn mistranslation ở 18 câu, omission ở 12, lexical choice ở 6, fluency ở 7, và named entities/numbers ở 2. Đây là giao nhau của loại nhãn, không khẳng định lỗi cụ thể giống nhau.

Trong mẫu, có ít nhất một nhãn lỗi ở 36/50 prediction LSTM và 39/50 prediction Transformer. Có `no_clear_error` ở 14 và 11 prediction tương ứng. Xem thêm [bảng thống kê tái lập](../results/analysis/t7/t7_error_statistics.md) và [JSON](../results/analysis/t7/t7_error_statistics.json).

## 6. Phân tích theo độ dài câu

| Độ dài source | Số câu | LSTM có ≥1 lỗi | Transformer có ≥1 lỗi | LSTM `no_clear_error` | Transformer `no_clear_error` |
|---|---:|---:|---:|---:|---:|
| ≤10 từ | 16 | 7 (43,8%) | 8 (50,0%) | 9 | 8 |
| 11–20 từ | 17 | 12 (70,6%) | 14 (82,4%) | 5 | 3 |
| 21–30 từ | 10 | 10 (100%) | 10 (100%) | 0 | 0 |
| >30 từ | 7 | 7 (100%) | 7 (100%) | 0 | 0 |

Các nhóm dài có tỷ lệ prediction mang ít nhất một nhãn cao trong mẫu này; nhóm >30 chỉ có 7 câu. Đây là thống kê mô tả của mẫu phân tầng, không đủ để kết luận mô hình nào xử lý câu dài tốt hơn. Số lần xuất hiện của từng loại nhãn theo nhóm được liệt kê trong bảng thống kê và biểu diễn trong heatmap.

![Số prediction có lỗi theo độ dài câu](../results/analysis/t7/error_distribution_by_length.png)

![Số nhãn theo loại lỗi và độ dài câu](../results/analysis/t7/error_type_by_length.png)

![Tổng quan số bản dịch có lỗi và chưa thấy lỗi rõ](../results/analysis/t7/translation_quality_overview.png)

Biểu đồ loại lỗi theo mô hình: ![Phân bố loại lỗi](../results/analysis/t7/error_type_distribution.png)

## 7. Ví dụ dịch tiêu biểu

Các ví dụ dưới đây trích nguyên văn từ bảng chú giải. Nhãn và nhận xét là đề xuất sơ bộ, chưa được nhóm xác nhận độc lập.

### Test index 115 — đại từ và omission

- **Source:** He didn't want to play like the other babies did, and in fact, he didn't seem very interested in me whatsoever.
- **Reference:** Em không muốn chơi đùa như các em bé khác, và trong thực tế, em có vẻ chẳng thích thú gì đến tôi hay điều gì khác hết.
- **LSTM:** Anh ấy không muốn chơi như những đứa trẻ khác, và thực tế, ông ấy không có vẻ thích thú với tôi.
- **Transformer:** Ông ấy không muốn chơi như những đứa trẻ khác đã làm, và thực tế, ông dường như không quan tâm đến tôi.
- **Nhận xét:** Rà soát bỏ nhãn omission vì `whatsoever` tăng cường phủ định chứ không nêu riêng “hay điều gì khác”. Cả hai nhận lexical choice do đại từ không hợp sắc thái khi nói về em bé. Reference có thể thêm ý “hay điều gì khác”.

### Test index 293 — source/reference bất đồng địa danh

- **Source:** When Charles Darwin went across the Atlantic in 1832 on the Beagle, he saw the turkey vulture, and he said, "These are disgusting birds with bald scarlet heads that are formed to revel in putridity."
- **Reference:** Khi Charles Darwin vượt qua Thái Bình Dương năm 1832 từ tàu Beagle, ông thấy những con kền kền Thổ Nhĩ Kỳ, Ông nói, "Những con chim này thật kinh tởm với cái đầu trọc đỏ chói được tạo ra để hoan hỉ trong hôi thối
- **LSTM:** Khi Charles Darwin vượt qua Đại Tây Dương năm 1832
- **Transformer:** Khi Charles Darwin đi qua Đại Tây Dương vào năm 1832 trên bờ biển Beagle,
- **Nhận xét:** Cả hai giữ đúng Atlantic, nhưng prediction bị cắt/thiếu phần sau; Transformer còn dịch sai quan hệ `on the Beagle`. Không xem “Đại Tây Dương” là lỗi chỉ vì reference ghi Thái Bình Dương.

### Test index 408 — số lượng trong reference

- **Source:** Here you can see how hundreds of thousands of people stood up and protested for change.
- **Reference:** Bạn có thể thấy ở đây cách mà hàng ngàn người dân đứng lên và biểu tình cho sự thay đổi.
- **LSTM:** Ở đây bạn có thể thấy hàng trăm ngàn người đã đứng dậy và phản đối sự thay đổi.
- **Transformer:** Ở đây bạn có thể thấy hàng trăm ngàn người đứng dậy và phản đối cho sự thay đổi.
- **Nhận xét:** Hai prediction giữ đúng lượng người so với source; reference ghi thiếu. Cả hai vẫn dịch sai hướng nghĩa `protested for change` thành phản đối sự thay đổi.

### Test index 470 — nghĩa của hubs

- **Source:** You can see the hubs, like who are the leaders in the group.
- **Reference:** Bạn có thể thấy được những phần trọng yếu nhất, giống như là những người lãnh đạo trong một nhóm.
- **LSTM:** Bạn có thể thấy các trung tâm, như là những nhà lãnh đạo trong nhóm.
- **Transformer:** Bạn có thể thấy những con dao, như những người lãnh đạo trong nhóm.
- **Nhận xét:** `Các trung tâm` của LSTM có thể diễn đạt ý đầu mối. Transformer dịch `hubs` thành “những con dao”, sai ngữ nghĩa. Reviewer vẫn đề nghị xem thêm ngữ cảnh để chốt cách dịch hubs.

### Test index 580 — so what?

- **Source:** First question to answer for us: so what?
- **Reference:** Câu hỏi đầu tiên là: Gì cơ?
- **LSTM:** Câu hỏi đầu tiên là để trả lời cho chúng ta: thế nào?
- **Transformer:** Câu hỏi đầu tiên để trả lời cho chúng ta: Vậy thì sao?
- **Nhận xét:** Transformer giữ câu hỏi tu từ “Vậy thì sao?”; LSTM chuyển thành câu hỏi cách thức “thế nào?”.

### Test index 587 — but no simpler

- **Source:** Instead, as Einstein said, make everything as simple as possible, but no simpler.
- **Reference:** Thay vào đó, như Anh-xtanh đã nói: biến mọi thứ càng đơn giản càng tốt, nhưng đừng đơn giản hơn.
- **LSTM:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản nhất có thể, nhưng không còn đơn giản nữa.
- **Transformer:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản như có thể, nhưng không đơn giản hơn.
- **Nhận xét:** LSTM đổi nghĩa giới hạn của `but no simpler`; Transformer giữ ý giới hạn nhưng câu đầu còn gượng, nên nhận nhãn fluency.

### Test index 865 — cách diễn đạt Transformer hợp lý

- **Source:** I want to plant a whole block of gardens where people can share in the food in the same block.
- **Reference:** Tôi muốn trồng cả một mảnh vườn mà ở đó mọi người có thể chia sẻ đồ ăn.
- **LSTM:** Tôi muốn trồng cả một khối vườn nơi mà mọi người có thể chia sẻ trong thực phẩm trong cùng một khối.
- **Transformer:** Tôi muốn trồng toàn bộ khu vườn nơi mọi người có thể chia sẻ thức ăn trong cùng một khu nhà.
- **Nhận xét:** Transformer được gán `no_clear_error`; “khu nhà” là cách hiểu hợp lý của `block` trong câu này. LSTM có kết hợp từ thiếu tự nhiên.

### Test index 1057 — từ được trích dẫn

- **Source:** Never the word "I," and the word "we" 32 times.
- **Reference:** Không bao giờ có từ "Tôi, và từ" chúng ta "có 32 lần
- **LSTM:** Chưa bao giờ từ "Tôi" và từ "chúng ta" 32 lần.
- **Transformer:** Không bao giờ từ "Tôi" và từ "we" 32 lần.
- **Nhận xét:** Không gán omission cho việc giữ nguyên `we`, vì source đang nhắc đến từ được đếm. Hai prediction có cấu trúc fragment; Transformer còn giữ `we` trong câu tiếng Việt.

### Test index 1071 — ngày tháng trong reference

- **Source:** On March 11, 2011, I watched from home, as the rest of the world did, as the tragic events unfolded in Japan.
- **Reference:** Vào tháng 11 năm 2011, đang theo dõi tình hình thế giới tại nhà, tôi nhìn thấy các sự kiện bi thảm xảy ra tại Nhật Bản.
- **LSTM:** Vào ngày 11 tháng 3 năm 2011, tôi đã xem từ nhà, như phần còn lại của thế giới đã làm, như những sự kiện bi thảm đã được diễn ra ở Nhật Bản.
- **Transformer:** Vào ngày 11 tháng 3 năm 2011, tôi đã chứng kiến từ nhà, như phần còn lại của thế giới đã làm, như những sự kiện bi kịch xuất hiện ở Nhật Bản.
- **Nhận xét:** Hai prediction giữ đúng ngày 11/3/2011, còn reference ghi nhầm tháng 11. Rà soát gán fluency do cấu trúc lặp và gượng, không gán lỗi ngày.

### Test index 1259 — ẩn dụ về slavery

- **Source:** I want to shine a light on slavery.
- **Reference:** Tôi muốn đưa nô lệ ra ánh sáng.
- **LSTM:** Tôi muốn chiếu sáng lên chế độ nô lệ.
- **Transformer:** Tôi muốn chiếu sáng trên khu ổ chuột.
- **Nhận xét:** LSTM giữ được ẩn dụ soi rọi vấn đề chế độ nô lệ; Transformer đổi `slavery` thành “khu ổ chuột”.

## 8. Nhận xét so sánh hai mô hình

Trong mẫu, Transformer có nhiều nhãn mistranslation và omission hơn; LSTM có nhiều lexical choice hơn. Hai mô hình cùng có 11 nhãn fluency. Từng câu có thể cho kết quả khác nhau: Transformer giữ nghĩa tốt hơn ở 580, 587 và 865; LSTM gần nghĩa hơn ở 470 và 1259; cả hai còn lỗi ở 293 và 408.

BLEU corpus trên toàn bộ 1.268 câu test là 29,43 cho LSTM Attention và 28,05 cho Transformer. Đây là số liệu toàn tập, không phải thống kê lỗi trên mẫu 50 câu. BLEU đo độ trùng n-gram và không trực tiếp đo độ chính xác ngữ nghĩa. Không thể từ các count trên kết luận khác biệt có ý nghĩa thống kê hoặc mô hình nào tốt hơn trong mọi trường hợp.

## 9. Hạn chế và hướng hoàn thiện

Mẫu được chọn có chủ đích, quota theo độ dài không tỷ lệ với test. Sentence-level BLEU dùng hỗ trợ lấy mẫu, không xác nhận ngữ nghĩa. Các nhãn hiện là đề xuất sơ bộ có hỗ trợ AI, chưa được nhóm xác nhận độc lập; chưa có phân xử của người song ngữ hay đo độ đồng thuận.

Một số reference/source cần kiểm tra riêng: câu 293 source nói Atlantic nhưng reference ghi Thái Bình Dương; câu 408 source là “hundreds of thousands” nhưng reference ghi “hàng ngàn”; câu 1071 source là ngày 11/3/2011 nhưng reference ghi tháng 11; câu 249 reference có thể đổi “down stairs” thành “xuống sàn”; câu 749 source có thể là lỗi transcript “We'll/Well” và reference dịch “non-invasive” thiếu chính xác. Câu 115 reference có thể thêm “hay điều gì khác” ngoài nghĩa nhấn mạnh của `whatsoever`. Các sai khác này không được quy tự động thành lỗi của mô hình.

Có **17 câu cần thêm ngữ cảnh**: `82, 115, 299, 394, 470, 580, 607, 829, 865, 875, 935, 1046, 1057, 1071, 1081, 1116, 1259`. Nhóm cần xem thêm bài nói, transcript hoặc đối chiếu người đánh giá song ngữ trước khi dùng nhãn như kết quả nghiên cứu chính thức.

## 10. Kết luận

Phân tích 50 câu cho thấy các lỗi được đề xuất thường gặp nhất là mistranslation và omission ở cả hai mô hình; đồng thời có nhiều trường hợp cả hai bản dịch giữ nghĩa dù cách diễn đạt khác reference. Kết quả giúp chọn ví dụ và định hướng kiểm tra lỗi, nhưng hiện chỉ là nhãn sơ bộ có hỗ trợ AI. Sau khi nhóm xác nhận bằng người đánh giá song ngữ, có thể cập nhật cột adjudication riêng mà không ghi đè lịch sử chú giải.

### Tái lập

Từ thư mục gốc, chạy hai lệnh sau trong môi trường dự án:

```bash
.venv/bin/python -m src.evaluation.translation_error_analysis
.venv/bin/python -m src.evaluation.summarize_t7_error_analysis
```

Lệnh đầu kiểm tra alignment và tái tạo CSV mẫu cùng biểu đồ mẫu/BLEU. Lệnh thứ hai kiểm tra các bảng chú giải, giữ nguyên dữ liệu đầu vào, rồi tái tạo thống kê, CSV tích hợp và biểu đồ lỗi. Không có lệnh nào huấn luyện hoặc chạy inference.
