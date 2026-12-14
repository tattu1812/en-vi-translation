# T7 — Translation Error Analysis (English → Vietnamese)

## 1. Mục tiêu nghiên cứu

Phân tích định tính 50 câu từ `tst2013` để so sánh bản dịch của Seq2Seq BiLSTM + Luong Attention + Input Feeding và Transformer Encoder–Decoder 3 lớp. Bản tổng hợp này giữ riêng nhãn AI vòng 1 và nhãn sau rà soát AI vòng 2. **Chưa có nhãn nào được nhóm xác nhận thủ công.** Các tần suất dưới đây là kết quả AI-assisted preliminary analysis trên mẫu có chủ đích, không phải tỷ lệ lỗi đại diện cho 1.268 câu test.

## 2. Nguồn dữ liệu và cách chọn mẫu

| Nội dung | Artifact |
|---|---|
| Source EN | `src/data/processed/test.en` |
| Reference VI | `src/data/processed/test.vi` |
| LSTM Attention Beam 5 | `results/bleu/lstm_attention_beam5/predictions.vi` |
| Transformer 3 lớp Beam 5 | `results/bleu/transformer3_beam5/predictions.vi` |
| Mẫu 50 câu, seed 42 | `results/analysis/t7/t7_translation_error_analysis.csv` |
| Nhãn AI vòng 1 | `results/analysis/t7/t7_ai_error_review.csv` |
| Rà soát AI vòng 2 | `results/analysis/t7/T7_full_50_sentences_100_translations_review.csv` |
| Tóm tắt do vòng 2 cung cấp | `results/analysis/t7/T7_FULL_REVIEW_SUMMARY.md` |
| CSV tích hợp và thống kê tái lập | `results/analysis/t7/t7_integrated_error_review.csv`, `t7_reviewed_statistics.json`, `t7_reviewed_statistics_tables.md` |

Mẫu giai đoạn 1 lấy theo quota độ dài: ≤10 từ: 16 câu; 11–20: 17; 21–30: 10; >30: 7. Trong mỗi nhóm, chọn luân phiên từ bốn ô theo trung vị sentence-level BLEU của hai mô hình trên test: cả hai cao, chỉ LSTM cao, chỉ Transformer cao, cả hai thấp. BLEU chỉ hỗ trợ đa dạng hóa ví dụ; không được dùng làm bằng chứng duy nhất cho đúng/sai ngữ nghĩa. Chỉ số dòng `test_index` là 0-based.

Script tổng hợp xác nhận đúng 50 index, không trùng/thiếu; source, reference, predictions và sentence BLEU khớp nguyên văn giữa CSV giai đoạn 1, nhãn vòng 1 và file vòng 2. Không huấn luyện hoặc inference lại.

## 3. Quy trình đánh giá lỗi

Vòng 1 đưa ra nhãn AI sơ bộ cho 100 bản dịch. Vòng 2 đọc lại độc lập toàn bộ 50 source, reference và 100 prediction; các cột `reviewed_lstm_*`, `reviewed_transformer_*` lưu nhãn và bằng chứng mới. Hai lượt đều có nguồn gốc `independent_assistant_review;not_human_verified` và trạng thái `provisional`. CSV tích hợp giữ nguyên cả hai lượt, không ghi đè nhãn vòng 1 hay cột chờ xác nhận thủ công.

Tập nhãn prediction thay đổi giữa vòng 1 và vòng 2 ở **34/100 lượt** (19 LSTM, 15 Transformer), trải trên **22/50 câu**; tính theo nhãn cụ thể có **59 lần thêm/bỏ**. Một phần thay đổi là sửa đánh giá ngữ nghĩa; một phần là đổi ranh giới giữa `word_order_grammar` và `fluency`. Đây là thay đổi đề xuất của reviewer AI vòng 2, không phải adjudication của người.

## 4. Hệ thống nhãn

Một prediction có thể nhận nhiều nhãn. `no_clear_error` dùng khi không thấy lỗi rõ trong câu và ngữ cảnh đang có; không bảo đảm bản dịch hoàn hảo. Khác reference nhưng vẫn giữ đúng nghĩa source không bị xem là lỗi.

| Nhãn | Ý nghĩa |
|---|---|
| `omission` | Bỏ sót thông tin quan trọng |
| `addition` | Thêm thông tin không có trong source |
| `mistranslation` | Chuyển tải sai nghĩa |
| `lexical_choice` | Chọn từ chưa phù hợp ngữ cảnh |
| `repetition` | Lặp bất thường |
| `word_order_grammar` | Sai trật tự hoặc ngữ pháp |
| `named_entities_numbers` | Sai tên riêng, con số hoặc đơn vị |
| `fluency` | Thiếu tự nhiên hoặc khó hiểu |
| `no_clear_error` | Chưa thấy lỗi rõ ràng |

Mỗi prediction có ghi chú bằng chứng ở cột `reviewed_*_evidence`. Cờ `review_context_needed=yes` cho biết cần thêm ngữ cảnh để chốt diễn giải hoặc mức độ lỗi. Không có trường nào được ghi là nhãn người xác nhận.

## 5. Kết quả sau hai lượt AI

Bảng được tính từ `T7_full_50_sentences_100_translations_review.csv` bằng `src/evaluation/summarize_t7_review.py`. Mẫu số tỷ lệ là 50 prediction cho mỗi mô hình. Vì một prediction có thể có nhiều nhãn, tỷ lệ lỗi cộng lại có thể vượt 100%.

| Nhãn vòng 2 | LSTM n | LSTM % | Transformer n | Transformer % |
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

Vòng 2 ghi nhận 36/50 prediction LSTM và 39/50 prediction Transformer có ít nhất một nhãn lỗi. Đây là count trên mẫu, không phải kiểm định ý nghĩa thống kê. Nhãn cùng xuất hiện ở cả hai mô hình trên cùng câu gồm: mistranslation 18 câu, omission 12, lexical choice 6, fluency 7 và named entities/numbers 2. Cùng loại nhãn không có nghĩa lỗi cụ thể hoặc mức độ nghiêm trọng giống nhau.

Tóm tắt số liệu được script tạo trực tiếp từ CSV tại [bảng thống kê tái lập](../results/analysis/t7/t7_reviewed_statistics_tables.md) và [JSON thống kê](../results/analysis/t7/t7_reviewed_statistics.json).

## 6. So sánh LSTM và Transformer

Trong mẫu này, Transformer nhận nhiều nhãn mistranslation hơn LSTM (25 so với 21) và omission nhiều hơn (15 so với 13); LSTM nhận nhiều lexical choice hơn (11 so với 9). Hai mô hình có cùng số nhãn fluency (11). LSTM có `no_clear_error` ở 14 prediction và Transformer ở 11.

Đây không chứng minh Transformer nói chung kém hơn LSTM: 50 câu được chọn có chủ đích, nhãn là AI sơ bộ, các loại lỗi có thể chồng lấp, và chưa có đánh giá của người song ngữ. Có ví dụ Transformer giữ đúng ý tốt hơn (580, 587, 865), LSTM tốt hơn (470, 1259), và cả hai đều lỗi (293, 408).

Corpus BLEU trên toàn bộ 1.268 câu test là **29,43 cho LSTM Attention** và **28,05 cho Transformer**. Đây là đo overlap tự động trên toàn tập, độc lập với thống kê nhãn của mẫu 50 câu; BLEU không đo trực tiếp độ đúng nghĩa.

## 7. Phân bố nhãn theo độ dài

| Nhóm nguồn | n | LSTM có ≥1 nhãn lỗi | Transformer có ≥1 nhãn lỗi | LSTM `no_clear_error` | Transformer `no_clear_error` |
|---|---:|---:|---:|---:|---:|
| ≤10 | 16 | 7 (43,8%) | 8 (50,0%) | 9 | 8 |
| 11–20 | 17 | 12 (70,6%) | 14 (82,4%) | 5 | 3 |
| 21–30 | 10 | 10 (100%) | 10 (100%) | 0 | 0 |
| >30 | 7 | 7 (100%) | 7 (100%) | 0 | 0 |

Phân rã từng nhãn ở cả bốn nhóm được tính trong bảng thống kê được sinh tự động và heatmap dưới đây. Mẫu có số câu dài ít (7 câu >30 từ); kết quả 100% gán ít nhất một lỗi ở nhóm 21–30 và >30 chỉ mô tả cách AI review các câu đã chọn. Không suy ra LSTM xử lý câu dài tốt hơn hoặc Transformer kém hơn nói chung.

Bảng sinh tự động cho biết số lần từng nhãn xuất hiện trong mỗi nhóm: [T7 reviewed statistics tables](../results/analysis/t7/t7_reviewed_statistics_tables.md).

![So sánh số prediction theo loại lỗi, nhãn AI sau hai lượt](../results/analysis/t7/reviewed_error_type_counts.png)

![Prediction có ít nhất một nhãn lỗi theo độ dài](../results/analysis/t7/reviewed_error_by_length.png)

![Phân bố từng loại nhãn theo độ dài](../results/analysis/t7/reviewed_error_label_heatmap_by_length.png)

![Số prediction no_clear_error](../results/analysis/t7/reviewed_no_clear_error.png)

Tất cả biểu đồ trên là **nhãn AI sau hai lượt, chưa được nhóm xác nhận thủ công**. Biểu đồ BLEU và phân bố mẫu giai đoạn 1 không bị thay đổi.

## 8. Ví dụ tiêu biểu

Các nhãn dưới đây là kết quả AI vòng 2. Source, reference và prediction được trích nguyên văn từ CSV tích hợp.

### 8.1. test_index 115 — không gán omission quá mức

- **Source EN:** He didn't want to play like the other babies did, and in fact, he didn't seem very interested in me whatsoever.
- **Reference VI:** Em không muốn chơi đùa như các em bé khác, và trong thực tế, em có vẻ chẳng thích thú gì đến tôi hay điều gì khác hết.
- **LSTM:** Anh ấy không muốn chơi như những đứa trẻ khác, và thực tế, ông ấy không có vẻ thích thú với tôi.
- **Transformer:** Ông ấy không muốn chơi như những đứa trẻ khác đã làm, và thực tế, ông dường như không quan tâm đến tôi.
- **Đánh giá vòng 2:** Cả hai là `lexical_choice`: đại từ “anh ấy/ông ấy” không hợp sắc thái khi nói về em bé. Vòng 2 bỏ nhãn omission vì “whatsoever” tăng cường phủ định, không tạo mệnh đề “hay điều gì khác” như reference thêm vào.

### 8.2. test_index 293 — source và reference bất đồng địa danh

- **Source EN:** When Charles Darwin went across the Atlantic in 1832 on the Beagle, he saw the turkey vulture, and he said, "These are disgusting birds with bald scarlet heads that are formed to revel in putridity."
- **Reference VI:** Khi Charles Darwin vượt qua Thái Bình Dương năm 1832 từ tàu Beagle, ông thấy những con kền kền Thổ Nhĩ Kỳ, Ông nói, "Những con chim này thật kinh tởm với cái đầu trọc đỏ chói được tạo ra để hoan hỉ trong hôi thối
- **LSTM:** Khi Charles Darwin vượt qua Đại Tây Dương năm 1832
- **Transformer:** Khi Charles Darwin đi qua Đại Tây Dương vào năm 1832 trên bờ biển Beagle,
- **Đánh giá vòng 2:** LSTM có omission vì dừng câu sớm. Transformer cũng bỏ phần lớn câu và mistranslate “on the Beagle” thành “trên bờ biển Beagle”. Cả hai giữ đúng Atlantic; không phạt hai bản dịch vì khác reference “Thái Bình Dương”.

### 8.3. test_index 408 — reference thiếu chính xác số lượng

- **Source EN:** Here you can see how hundreds of thousands of people stood up and protested for change.
- **Reference VI:** Bạn có thể thấy ở đây cách mà hàng ngàn người dân đứng lên và biểu tình cho sự thay đổi.
- **LSTM:** Ở đây bạn có thể thấy hàng trăm ngàn người đã đứng dậy và phản đối sự thay đổi.
- **Transformer:** Ở đây bạn có thể thấy hàng trăm ngàn người đứng dậy và phản đối cho sự thay đổi.
- **Đánh giá vòng 2:** Cả hai giữ đúng quy mô “hàng trăm ngàn” so với reference “hàng ngàn”, nhưng dịch sai hướng “protested for change” thành “phản đối sự thay đổi”; Transformer thêm cấu trúc gượng “phản đối cho”. Nhãn mistranslation của cả hai không liên quan đến lượng người.

### 8.4. test_index 470 — Transformer nhầm nghĩa của hubs

- **Source EN:** You can see the hubs, like who are the leaders in the group.
- **Reference VI:** Bạn có thể thấy được những phần trọng yếu nhất, giống như là những người lãnh đạo trong một nhóm.
- **LSTM:** Bạn có thể thấy các trung tâm, như là những nhà lãnh đạo trong nhóm.
- **Transformer:** Bạn có thể thấy những con dao, như những người lãnh đạo trong nhóm.
- **Đánh giá vòng 2:** LSTM được gán `no_clear_error`; “các trung tâm” có thể chuyển tải ý đầu mối. Transformer mistranslates “hubs” thành “những con dao”. Reviewer vẫn đánh dấu cần ngữ cảnh để chốt nghĩa chính xác của hubs.

### 8.5. test_index 580 — Transformer giữ ý “so what?” tốt hơn

- **Source EN:** First question to answer for us: so what?
- **Reference VI:** Câu hỏi đầu tiên là: Gì cơ?
- **LSTM:** Câu hỏi đầu tiên là để trả lời cho chúng ta: thế nào?
- **Transformer:** Câu hỏi đầu tiên để trả lời cho chúng ta: Vậy thì sao?
- **Đánh giá vòng 2:** LSTM mistranslates câu hỏi hệ quả/ý nghĩa thành câu hỏi cách thức. Transformer giữ được câu hỏi tu từ “Vậy thì sao?”. Context vẫn được đánh dấu cần review.

### 8.6. test_index 587 — Transformer giữ “but no simpler”

- **Source EN:** Instead, as Einstein said, make everything as simple as possible, but no simpler.
- **Reference VI:** Thay vào đó, như Anh-xtanh đã nói: biến mọi thứ càng đơn giản càng tốt, nhưng đừng đơn giản hơn.
- **LSTM:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản nhất có thể, nhưng không còn đơn giản nữa.
- **Transformer:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản như có thể, nhưng không đơn giản hơn.
- **Đánh giá vòng 2:** LSTM đổi nghĩa giới hạn “no simpler” thành “không còn đơn giản nữa”, nhận nhãn mistranslation. Transformer giữ ý giới hạn nhưng câu “đơn giản như có thể” còn gượng, nên nhận fluency.

### 8.7. test_index 865 — Transformer có cách dịch hợp lý

- **Source EN:** I want to plant a whole block of gardens where people can share in the food in the same block.
- **Reference VI:** Tôi muốn trồng cả một mảnh vườn mà ở đó mọi người có thể chia sẻ đồ ăn.
- **LSTM:** Tôi muốn trồng cả một khối vườn nơi mà mọi người có thể chia sẻ trong thực phẩm trong cùng một khối.
- **Transformer:** Tôi muốn trồng toàn bộ khu vườn nơi mọi người có thể chia sẻ thức ăn trong cùng một khu nhà.
- **Đánh giá vòng 2:** LSTM có lexical choice/fluency ở “khối vườn” và “chia sẻ trong thực phẩm”. Transformer được gán `no_clear_error`; “khu nhà” là cách hiểu hợp lý trong ngữ cảnh block, dù reviewer ghi cần ngữ cảnh địa phương để chốt.

### 8.8. test_index 1057 — không xem giữ “we” là omission

- **Source EN:** Never the word "I," and the word "we" 32 times.
- **Reference VI:** Không bao giờ có từ "Tôi, và từ" chúng ta "có 32 lần
- **LSTM:** Chưa bao giờ từ "Tôi" và từ "chúng ta" 32 lần.
- **Transformer:** Không bao giờ từ "Tôi" và từ "we" 32 lần.
- **Đánh giá vòng 2:** Không gán omission cho Transformer: câu đang nói về từ ngữ được đếm, nên giữ literal “we” không đồng nghĩa bỏ nội dung. LSTM nhận fluency; Transformer nhận lexical choice/fluency vì để “we” giữa cấu trúc tiếng Việt và cả hai output đều là fragment. Cần ngữ cảnh để xác định cách trình bày phù hợp.

### 8.9. test_index 1259 — phân biệt cách nói ẩn dụ với sai nghĩa

- **Source EN:** I want to shine a light on slavery.
- **Reference VI:** Tôi muốn đưa nô lệ ra ánh sáng.
- **LSTM:** Tôi muốn chiếu sáng lên chế độ nô lệ.
- **Transformer:** Tôi muốn chiếu sáng trên khu ổ chuột.
- **Đánh giá vòng 2:** LSTM được gán `no_clear_error`: cách nói hơi literal nhưng giữ ẩn dụ soi rọi vấn đề chế độ nô lệ. Transformer mistranslates “slavery” thành “khu ổ chuột”, thay đổi chủ đề trọng tâm. Context vẫn cần để chốt sắc thái ẩn dụ.

## 9. Reference/source có vấn đề

Các vấn đề này được lưu riêng ở `review_reference_or_source_issue` hoặc ghi chú audit bổ sung; không biến thành lỗi prediction nếu mô hình dịch sát source.

- **293:** source nói Atlantic (Đại Tây Dương), reference ghi Thái Bình Dương. Prediction nói Đại Tây Dương là đúng source.
- **408:** source nói hundreds of thousands (hàng trăm nghìn), reference ghi hàng ngàn. Hai mô hình đúng lượng người; lỗi ở cụm “protested for change”.
- **1071:** source “March 11, 2011” là ngày 11 tháng 3 năm 2011; reference ghi tháng 11 năm 2011. Cả hai prediction giữ đúng ngày, nhưng được gán lỗi fluency ở câu dài.
- **249:** reference dịch “pushed me down stairs” thành “đẩy tôi xuống sàn”, có thể làm sai hành động; “coffee grinds” còn để nguyên một phần tiếng Anh. Tách lỗi reference khỏi lỗi ignition/coffee grinds và omission trong prediction.
- **749:** source có “We'll, they're both non-invasive.”, nhiều khả năng transcript nghe nhầm “Well”. Reference “không xâm hạm lẫn nhau” cũng không diễn đạt tự nhiên nghĩa non-invasive (“không xâm lấn”). Cần kiểm tra transcript gốc trước khi kết luận lỗi ở đoạn mở và cụm này của mô hình.
- **115:** reference thêm “hay điều gì khác hết”, trong khi “whatsoever” có thể chỉ nhấn mạnh phủ định “không hứng thú với tôi chút nào”.
- **1071** và các trường hợp reference khác được đánh dấu riêng trong CSV tích hợp; không sửa dữ liệu test/reference gốc.

## 10. Hạn chế

- Mẫu 50 câu được chọn có chủ đích theo độ dài và BLEU, không đại diện thống kê cho toàn bộ test.
- Hai lượt đều do AI hỗ trợ; reviewer AI thứ hai không phải người đánh giá độc lập đã được kiểm chứng về trình độ song ngữ.
- Một reference duy nhất có thể thiếu hoặc chứa lỗi; source transcript cũng có thể có lỗi nhận dạng như khả năng “We'll/Well” ở câu 749.
- Cụm từ phụ thuộc ngữ cảnh, đại từ, slang, ẩn dụ và câu rời cần xem đoạn nói đầy đủ.
- Nhãn đa trị; số lượng nhãn không phải xác suất lỗi, độ nghiêm trọng, hay kiểm định thống kê.
- Sentence BLEU hỗ trợ mô tả chuỗi, không đo trực tiếp tính đúng nghĩa.

## 11. Câu cần nhóm xác nhận

Vòng 2 đánh dấu cần ngữ cảnh ở **17 câu**: `82, 115, 299, 394, 470, 580, 607, 829, 865, 875, 935, 1046, 1057, 1071, 1081, 1116, 1259`. Các điểm trọng yếu gồm: 299 (MPs là quân cảnh hay thành viên quốc hội), 470 (nghĩa hubs), 580 (ngữ điệu câu hỏi), 865 (block/khu phố), 875 (slang get gangsta), 935 (xưng hô), 1046 (they chỉ ai), 1057 (fragment/trích từ được đếm), 1071 (mạch câu), 1116 (ngữ cảnh phục hồi ảnh), 1259 (ẩn dụ).

Ngoài ra, nhóm nên xác nhận reference/source ở 249, 293, 408 và 749, và tham chiếu ngày tháng ở 1071. Cột `review_context_needed` và `review_reference_or_source_issue` trong integrated CSV chứa danh sách đầy đủ. Tất cả hàng vẫn mang `review_status=provisional`; chưa có adjudicated/human-confirmed labels.

## 12. Kết luận và hướng tiếp theo

Sau hai lượt AI, mẫu có nhiều nhãn mistranslation và omission cho cả hai mô hình. Transformer có nhiều nhãn mistranslation/omission hơn trong mẫu này; LSTM có nhiều lexical choice hơn. Những quan sát này chỉ mô tả 50 câu đã lấy, không chứng minh khác biệt tổng quát hoặc có ý nghĩa thống kê. Có ví dụ mỗi mô hình xử lý tốt hơn một số cấu trúc riêng, và có nhiều câu cả hai cùng mắc lỗi.

Trước khi đưa tần suất lỗi vào kết luận cuối kỳ, nhóm cần người đánh giá song ngữ adjudicate các câu cần ngữ cảnh và kiểm tra các reference/source issue. Nên lưu nhãn người xác nhận ở cột mới, giữ nguyên nhãn AI hai vòng và lưu người review/ngày review. BLEU toàn test (LSTM 29,43; Transformer 28,05) cần được báo riêng như một phép đo tự động, không thay thế đánh giá ngữ nghĩa.

### Tái lập thống kê và biểu đồ

Từ thư mục gốc, chạy:

```bash
.venv/bin/python -m src.evaluation.summarize_t7_review
```

Script kiểm tra ba CSV, xác nhận alignment, nhãn vòng 1/vòng 2, provenance và bằng chứng; rồi tạo integrated CSV, JSON/bảng Markdown thống kê và bốn biểu đồ. Script không sửa CSV nguồn vòng 1/vòng 2, CSV mẫu, BLEU hoặc các biểu đồ BLEU/chọn mẫu giai đoạn 1. Không chạy huấn luyện/inference.
