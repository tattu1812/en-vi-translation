# T7 — Phân tích lỗi dịch Anh–Việt

> **Trạng thái hiện tại:** Nhóm đã rà soát 50 câu với 150 bản dịch của LSTM, Transformer và EnViT5. Bảng kết quả dùng cho thống kê là `results/analysis/t7/t7_error_annotations.csv`; các bản chú giải lịch sử được lưu trong `results/analysis/t7/archive/`.

## 1. Mục tiêu phân tích

Nhóm lựa chọn 50 câu từ tập test để phân tích bản dịch của Seq2Seq BiLSTM với Luong Attention và Input Feeding, Transformer Encoder–Decoder 3 lớp, và EnViT5-base fine-tuned. Các bản dịch được đối chiếu với câu nguồn và bản dịch tham chiếu. Kết quả được tổng hợp theo từng loại lỗi và nhóm độ dài câu nhằm mô tả những điểm mạnh, hạn chế có thể quan sát trong mẫu.

Bảng kết quả cuối cùng ghi nhận bước rà soát độc lập của nhóm. Những trường hợp còn cần thêm ngữ cảnh được đánh dấu riêng. Các tỷ lệ chỉ mô tả 50 câu được chọn, không đại diện cho toàn bộ tập test.

## 2. Dữ liệu và phương pháp chọn mẫu

Thí nghiệm sử dụng IWSLT15 English–Vietnamese V3, SentencePiece BPE 8.000 token và tập test `tst2013` gồm 1.268 câu. Các file đầu vào là:

| Nội dung | Đường dẫn |
|---|---|
| Source EN | `src/data/processed/test.en` |
| Reference VI | `src/data/processed/test.vi` |
| LSTM Attention, Beam 5 | `results/bleu/lstm_attention_beam5/predictions.vi` |
| Transformer 3 lớp, Beam 5 | `results/bleu/transformer3_beam5/predictions.vi` |
| EnViT5-base fine-tuned, Beam 5 | `results/evaluation/envit5/eval_test/predictions.vi` |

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

Nhóm lưu bộ chú giải ban đầu trong `archive/t7_error_annotations_initial.csv`, bảng sau rà soát độc lập trong `archive/t7_error_annotations_reviewed.csv`, và bảng tổng hợp trong `t7_error_annotations.csv`. Tên cột dùng `initial_*` và `*_reviewed_*` để phân biệt hai bộ nhãn; bằng chứng, độ tin cậy, trạng thái cần ngữ cảnh và provenance được giữ lại.

Tập nhãn thay đổi ở 34/100 prediction (19 LSTM, 15 Transformer), trên 22/50 câu. Tính theo từng nhãn có 59 lần thêm hoặc bỏ. Một phần thay đổi liên quan đến đánh giá lại nghĩa; một phần điều chỉnh ranh giới giữa fluency và word order/grammar. Trạng thái provisional trong dữ liệu lịch sử phản ánh giai đoạn chú giải trước khi nhóm hoàn thành rà soát.

EnViT5 có annotation riêng được neo vào nguyên văn prediction và SHA-256 theo `test_index`. Các sửa đổi theo kiểm toán (219, 267, 299, 358, 829, 928, 1116) được ghi trong provenance là `audit_revision_2026-12-16`; bản ghi được giữ trong dữ liệu lịch sử để truy vết và đối chiếu với kết quả cuối cùng. Script tổng hợp xác minh prediction, source và reference canonical trước khi tính thống kê.

## 5. Kết quả thống kê

Các thống kê của cả ba mô hình được tính từ các cột nhãn trong bảng hợp nhất `t7_error_annotations.csv` bằng `summarize_t7_error_analysis.py`. Các file trong `archive/` lưu các giai đoạn chú giải trước đó và hỗ trợ truy vết, không phải nguồn nhãn cuối được dùng để tính bảng thống kê hiện tại. Mẫu số là 50 prediction mỗi mô hình. Vì nhãn đa trị, tổng tỷ lệ có thể vượt 100%.

| Loại lỗi | LSTM n (%) | Transformer n (%) | EnViT5 n (%) |
|---|---:|---:|---:|
| `mistranslation` | 21 (42%) | 25 (50%) | 10 (20%) |
| `omission` | 13 (26%) | 15 (30%) | 5 (10%) |
| `lexical_choice` | 11 (22%) | 9 (18%) | 10 (20%) |
| `fluency` | 11 (22%) | 11 (22%) | 7 (14%) |
| `repetition` | 2 (4%) | 4 (8%) | 1 (2%) |
| `named_entities_numbers` | 2 (4%) | 2 (4%) | 2 (4%) |
| `addition` | 0 (0%) | 1 (2%) | 1 (2%) |
| `word_order_grammar` | 0 (0%) | 2 (4%) | 3 (6%) |
| `no_clear_error` | 14 (28%) | 11 (22%) | 26 (52%) |

Mistranslation là nhãn có tần suất cao nhất ở cả hai mô hình. Trên cùng câu, hai mô hình cùng nhận nhãn mistranslation ở 18 câu, omission ở 12, lexical choice ở 6, fluency ở 7, và named entities/numbers ở 2. Đây là giao nhau của loại nhãn, không khẳng định lỗi cụ thể giống nhau.

Trong mẫu, có ít nhất một nhãn lỗi ở 36/50 prediction LSTM, 39/50 Transformer và 24/50 EnViT5; `no_clear_error` lần lượt là 14, 11 và 26. Các nhãn đa trị nên một prediction có thể đóng góp nhiều loại lỗi. Xem [bảng thống kê tái lập](../results/analysis/t7/t7_error_statistics.md) và [JSON](../results/analysis/t7/t7_error_statistics.json); số liệu được tính trực tiếp từ CSV chú giải.

## 6. Phân tích theo độ dài câu

| Độ dài source | Số câu | LSTM có lỗi | Transformer có lỗi | EnViT5 có lỗi | EnViT5 `no_clear_error` |
|---|---:|---:|---:|---:|---:|
| ≤10 từ | 16 | 7 (43,8%) | 8 (50,0%) | 5 (31,2%) | 11 |
| 11–20 từ | 17 | 12 (70,6%) | 14 (82,4%) | 7 (41,2%) | 10 |
| 21–30 từ | 10 | 10 (100%) | 10 (100%) | 7 (70,0%) | 3 |
| >30 từ | 7 | 7 (100%) | 7 (100%) | 5 (71,4%) | 2 |

Các nhóm dài có tỷ lệ prediction mang ít nhất một nhãn cao trong mẫu này; nhóm >30 chỉ có 7 câu. Đây là thống kê mô tả của mẫu phân tầng, không đủ để kết luận mô hình nào xử lý câu dài tốt hơn. Số lần xuất hiện của từng loại nhãn theo nhóm được liệt kê trong bảng thống kê và biểu diễn trong heatmap.

![Số prediction có lỗi theo độ dài câu](../results/analysis/t7/error_distribution_by_length.png)

![Số nhãn theo loại lỗi và độ dài câu](../results/analysis/t7/error_type_by_length.png)

![Tổng quan số bản dịch có lỗi và chưa thấy lỗi rõ](../results/analysis/t7/translation_quality_overview.png)

Biểu đồ loại lỗi theo mô hình: ![Phân bố loại lỗi](../results/analysis/t7/error_type_distribution.png)

## 7. Ví dụ dịch tiêu biểu

Các ví dụ dưới đây được lấy từ tập mẫu T7 và đối chiếu với bảng đánh giá cuối cùng.

### Test index 115 — đại từ và omission

- **Source:** He didn't want to play like the other babies did, and in fact, he didn't seem very interested in me whatsoever.
- **Reference:** Em không muốn chơi đùa như các em bé khác, và trong thực tế, em có vẻ chẳng thích thú gì đến tôi hay điều gì khác hết.
- **LSTM:** Anh ấy không muốn chơi như những đứa trẻ khác, và thực tế, ông ấy không có vẻ thích thú với tôi.
- **Transformer:** Ông ấy không muốn chơi như những đứa trẻ khác đã làm, và thực tế, ông dường như không quan tâm đến tôi.
- **EnViT5:** Nó không muốn chơi đùa như những đứa trẻ khác, và thực tế, nó chẳng có chút hứng thú gì với tôi cả.
- **Nhận xét:** Rà soát bỏ nhãn omission vì `whatsoever` tăng cường phủ định chứ không nêu riêng “hay điều gì khác”. Cả hai nhận lexical choice do đại từ không hợp sắc thái khi nói về em bé. Reference có thể thêm ý “hay điều gì khác”.

### Test index 293 — source/reference bất đồng địa danh

- **Source:** When Charles Darwin went across the Atlantic in 1832 on the Beagle, he saw the turkey vulture, and he said, "These are disgusting birds with bald scarlet heads that are formed to revel in putridity."
- **Reference:** Khi Charles Darwin vượt qua Thái Bình Dương năm 1832 từ tàu Beagle, ông thấy những con kền kền Thổ Nhĩ Kỳ, Ông nói, "Những con chim này thật kinh tởm với cái đầu trọc đỏ chói được tạo ra để hoan hỉ trong hôi thối
- **LSTM:** Khi Charles Darwin vượt qua Đại Tây Dương năm 1832
- **Transformer:** Khi Charles Darwin đi qua Đại Tây Dương vào năm 1832 trên bờ biển Beagle,
- **EnViT5:** Khi Charles Darwin đi xuyên qua Đại Tây Dương vào năm 1832 trên đảo Becker, ông đã nhìn thấy những con chim ăn thịt gà...
- **Nhận xét:** Cả hai giữ đúng Atlantic, nhưng prediction bị cắt/thiếu phần sau; Transformer còn dịch sai quan hệ `on the Beagle`. Không xem “Đại Tây Dương” là lỗi chỉ vì reference ghi Thái Bình Dương.

### Test index 408 — số lượng trong reference

- **Source:** Here you can see how hundreds of thousands of people stood up and protested for change.
- **Reference:** Bạn có thể thấy ở đây cách mà hàng ngàn người dân đứng lên và biểu tình cho sự thay đổi.
- **LSTM:** Ở đây bạn có thể thấy hàng trăm ngàn người đã đứng dậy và phản đối sự thay đổi.
- **Transformer:** Ở đây bạn có thể thấy hàng trăm ngàn người đứng dậy và phản đối cho sự thay đổi.
- **EnViT5:** Ở đây bạn có thể thấy hàng trăm ngàn người đã đứng lên và phản đối sự thay đổi.
- **Nhận xét:** Hai prediction giữ đúng lượng người so với source; reference ghi thiếu. Cả hai vẫn dịch sai hướng nghĩa `protested for change` thành phản đối sự thay đổi.

### Test index 470 — nghĩa của hubs

- **Source:** You can see the hubs, like who are the leaders in the group.
- **Reference:** Bạn có thể thấy được những phần trọng yếu nhất, giống như là những người lãnh đạo trong một nhóm.
- **LSTM:** Bạn có thể thấy các trung tâm, như là những nhà lãnh đạo trong nhóm.
- **Transformer:** Bạn có thể thấy những con dao, như những người lãnh đạo trong nhóm.
- **EnViT5:** Bạn có thể thấy các trung tâm, như những người lãnh đạo trong nhóm.
- **Nhận xét:** `Các trung tâm` của LSTM có thể diễn đạt ý đầu mối. Transformer dịch `hubs` thành “những con dao”, sai ngữ nghĩa. Reviewer vẫn đề nghị xem thêm ngữ cảnh để chốt cách dịch hubs.

### Test index 580 — so what?

- **Source:** First question to answer for us: so what?
- **Reference:** Câu hỏi đầu tiên là: Gì cơ?
- **LSTM:** Câu hỏi đầu tiên là để trả lời cho chúng ta: thế nào?
- **Transformer:** Câu hỏi đầu tiên để trả lời cho chúng ta: Vậy thì sao?
- **EnViT5:** Câu hỏi đầu tiên để trả lời cho chúng ta: vậy thì sao?
- **Nhận xét:** Transformer giữ câu hỏi tu từ “Vậy thì sao?”; LSTM chuyển thành câu hỏi cách thức “thế nào?”.

### Test index 587 — but no simpler

- **Source:** Instead, as Einstein said, make everything as simple as possible, but no simpler.
- **Reference:** Thay vào đó, như Anh-xtanh đã nói: biến mọi thứ càng đơn giản càng tốt, nhưng đừng đơn giản hơn.
- **LSTM:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản nhất có thể, nhưng không còn đơn giản nữa.
- **Transformer:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản như có thể, nhưng không đơn giản hơn.
- **EnViT5:** Thay vào đó, như Einstein đã nói, làm mọi thứ đơn giản nhất có thể, nhưng không thể đơn giản hơn.
- **Nhận xét:** LSTM đổi nghĩa giới hạn của `but no simpler`; Transformer giữ ý giới hạn nhưng câu đầu còn gượng, nên nhận nhãn fluency.

### Test index 865 — cách diễn đạt Transformer hợp lý

- **Source:** I want to plant a whole block of gardens where people can share in the food in the same block.
- **Reference:** Tôi muốn trồng cả một mảnh vườn mà ở đó mọi người có thể chia sẻ đồ ăn.
- **LSTM:** Tôi muốn trồng cả một khối vườn nơi mà mọi người có thể chia sẻ trong thực phẩm trong cùng một khối.
- **Transformer:** Tôi muốn trồng toàn bộ khu vườn nơi mọi người có thể chia sẻ thức ăn trong cùng một khu nhà.
- **EnViT5:** Tôi muốn trồng cả một khu vườn nơi mà mọi người có thể chia sẻ thức ăn trong cùng một khu vườn.
- **Nhận xét:** Transformer diễn đạt `block` thành “khu nhà”; EnViT5 thu hẹp `a whole block of gardens` thành “cả một khu vườn” và lặp “trong cùng một khu vườn”, nên được ghi nhãn `omission` trong bảng tổng hợp. Cần thêm ngữ cảnh để xác định nghĩa của `block`; reference cũng lược `same block`. LSTM có kết hợp từ thiếu tự nhiên.

### Test index 1057 — từ được trích dẫn

- **Source:** Never the word "I," and the word "we" 32 times.
- **Reference:** Không bao giờ có từ "Tôi, và từ" chúng ta "có 32 lần
- **LSTM:** Chưa bao giờ từ "Tôi" và từ "chúng ta" 32 lần.
- **Transformer:** Không bao giờ từ "Tôi" và từ "we" 32 lần.
- **EnViT5:** Không bao giờ có từ "tôi," và từ "we" 32 lần.
- **Nhận xét:** Không gán omission cho việc giữ nguyên `we`, vì source đang nhắc đến từ được đếm. Hai prediction có cấu trúc fragment; Transformer còn giữ `we` trong câu tiếng Việt.

### Test index 1071 — ngày tháng trong reference

- **Source:** On March 11, 2011, I watched from home, as the rest of the world did, as the tragic events unfolded in Japan.
- **Reference:** Vào tháng 11 năm 2011, đang theo dõi tình hình thế giới tại nhà, tôi nhìn thấy các sự kiện bi thảm xảy ra tại Nhật Bản.
- **LSTM:** Vào ngày 11 tháng 3 năm 2011, tôi đã xem từ nhà, như phần còn lại của thế giới đã làm, như những sự kiện bi thảm đã được diễn ra ở Nhật Bản.
- **Transformer:** Vào ngày 11 tháng 3 năm 2011, tôi đã chứng kiến từ nhà, như phần còn lại của thế giới đã làm, như những sự kiện bi kịch xuất hiện ở Nhật Bản.
- **EnViT5:** Vào ngày 11 tháng 3 năm 2011, tôi đã quan sát từ nhà, như phần còn lại của thế giới, khi những sự kiện bi thảm xảy ra ở Nhật Bản.
- **Nhận xét:** Hai prediction giữ đúng ngày 11/3/2011, còn reference ghi nhầm tháng 11. Rà soát gán fluency do cấu trúc lặp và gượng, không gán lỗi ngày.

### Test index 1259 — ẩn dụ về slavery

- **Source:** I want to shine a light on slavery.
- **Reference:** Tôi muốn đưa nô lệ ra ánh sáng.
- **LSTM:** Tôi muốn chiếu sáng lên chế độ nô lệ.
- **Transformer:** Tôi muốn chiếu sáng trên khu ổ chuột.
- **EnViT5:** Tôi muốn chiếu sáng cho nạn nô lệ.
- **Nhận xét:** LSTM giữ được ẩn dụ soi rọi vấn đề chế độ nô lệ; Transformer đổi `slavery` thành “khu ổ chuột”. EnViT5 giữ đúng chủ đề nhưng “chiếu sáng cho” gượng trong ẩn dụ này, nên nhận nhãn `lexical_choice` trong bảng tổng hợp.

### Ví dụ EnViT5 trong mẫu T7

Nhận xét dưới đây đối chiếu source, reference, prediction và evidence trong bảng T7 hợp nhất. Nhóm đã ghi nhận bước rà soát các nhãn EnViT5; những trường hợp còn thiếu ngữ cảnh vẫn được đánh dấu để kiểm tra thêm.

| Test index | EnViT5 | Nhận xét |
|---:|---|---|
| 267 | “Tôi kết hôn với một người đàn ông tốt và nhẹ nhàng...” | Lược nghĩa “lại” của `remarried`; nhãn `omission`. |
| 935 | “Vậy là bạn nhận được học bổng này. Đúng vậy.” | “Học bổng” nằm ngay trong prediction này và dịch `this scholarship`; evidence được sửa để không nói nó thuộc câu trước. |
| 219 | “nơi tôi cô độc và tôi lạm dụng anh” | `cô độc` không diễn đạt `isolate you`; chưa kết luận đại từ sai khi chưa rõ người nghe/ngữ cảnh. Cần review. |
| 249 | “đổ cà phê vào đầu... người vợ bị thương” | Bỏ `grinds`; “bị thương” làm lệch nghĩa battered wife. |
| 293 | “trên đảo Becker... chim ăn thịt gà” | Beagle thành Becker, turkey vulture thành chim ăn thịt gà; source nói Atlantic, reference ghi Thái Bình Dương nên không tính “Đại Tây Dương” là lỗi. |
| 408 | “hàng trăm ngàn... phản đối sự thay đổi” | Lượng người đúng source dù reference ghi “hàng ngàn”; động từ đảo nghĩa `protested for change`. |
| 928 | “vùng đồng cỏ ven sông nuôi bò của cha tôi” | Giữ bò của cha, nhưng thêm “ven sông” ngoài `savanna grassland`; không gán omission. |
| 749 | “Chúng ta sẽ nói, chúng đều không gây tổn thương” | Có thể transcript là “Well”; non-invasive gần nghĩa “không gây tổn thương”. Cần kiểm tra source audio/transcript; reference cũng có lỗi. |
| 829 | “thực tế sản xuất này được sản xuất...” | Source cũng lặp `manufactured`; không gán nhãn repetition. Bản dịch chọn nghĩa “sản xuất” không phù hợp với “thực tại được tạo dựng”, làm câu gượng. |
| 1071 | “ngày 11 tháng 3 năm 2011... như phần còn lại của thế giới” | Ngày đúng source, reference ghi sai tháng; phần so sánh bị gượng/lược động từ. |
| 1116 | “Người phụ nữ mang chúng tôi những bức ảnh này rất may mắn” | Cấu trúc “mang chúng tôi” sai; lược ý giới hạn `as far as the photos go`, cần ngữ cảnh. |

Trong nhóm 10–30 từ, EnViT5 có nhiều `no_clear_error` hơn trong mẫu. Tuy nhiên, đây là mẫu phân tầng có chủ đích; một số câu vẫn cần đối chiếu thêm ngữ cảnh. Không suy rộng các tỷ lệ này ra toàn bộ test.

## 8. Nhận xét so sánh ba mô hình

### BLEU ba mô hình trên toàn bộ test

| Mô hình | Overall | ≤10 từ | 11–20 từ | 21–30 từ | >30 từ |
|---|---:|---:|---:|---:|---:|
| LSTM Attention (trained from scratch) | 29.4322 | 30.7375 | 30.4489 | 29.5868 | 27.8355 |
| Transformer Encoder–Decoder (trained from scratch) | 28.0519 | 28.9588 | 29.1958 | 27.5276 | 27.0369 |
| EnViT5-base (pretrained, fine-tuned) | 35.3076 | 35.5067 | 36.0679 | 34.9641 | 34.7364 |

Các số được đọc từ file `bleu.json` hiện có của từng mô hình; bảng tái lập ở [bleu_comparison.csv](../results/evaluation/model_comparison/bleu_comparison.csv), dữ liệu JSON và biểu đồ theo độ dài ở cùng thư mục. SacreBLEU dùng tokenizer 13a, case mixed, 1 reference; cả ba cấu hình decoding dùng beam 5. EnViT5 có metadata CUDA/fp32; môi trường và phần cứng chạy không được xác minh tương đương. EnViT5 là mô hình pretrained được fine-tune, còn LSTM và Transformer do nhóm huấn luyện từ đầu. Không thể quy chênh lệch BLEU chỉ cho kiến trúc.

BLEU cả ba mô hình được tính lại bằng `sacrebleu==2.6.0` từ prediction và test reference đã lưu. Overall, bốn nhóm độ dài, số câu và signature khớp chính xác từng `bleu.json`; không phát hiện chênh lệch nên không đổi BLEU. Metadata EnViT5 ghi split `test`, `num_predictions=1268`, `empty_predictions=0`. Annotation EnViT5 được ràng buộc thêm bằng nguyên văn prediction và SHA-256 theo index.

CSV `t7_three_model_predictions.csv` chứa 50 source, 50 reference và 150 bản dịch, giữ nguyên index của mẫu gốc. Các ví dụ EnViT5 bên trên lấy từ cùng CSV chú giải và **được tính trong thống kê nhãn**. Tại 293, EnViT5 giữ “Đại Tây Dương” đúng source (reference ghi “Thái Bình Dương”) nhưng dịch sai Beagle thành “đảo Becker” và `turkey vulture` thành “chim ăn thịt gà”; tại 408, giữ đúng “hàng trăm ngàn” theo source (reference ghi “hàng ngàn”) nhưng đảo nghĩa `protested for change`; tại 1071, giữ đúng ngày 11/3/2011 theo source (reference ghi tháng 11), dù cấu trúc so sánh còn gượng.

Tệp [bleu_comparison.md](../results/evaluation/model_comparison/bleu_comparison.md) và CSV ba mô hình được tạo bởi `src/evaluation/compare_envit5.py` và `src/evaluation/integrate_envit5_t7.py`. Lệnh tích hợp kiểm tra artifact hiện có và từ chối ghi đè nếu dữ liệu khác.

Trong mẫu, EnViT5 nhận `no_clear_error` ở 26 prediction so với 14 LSTM và 11 Transformer; nhãn lỗi EnViT5 thường gặp nhất là mistranslation và lexical choice (cùng 10). Các bản chú giải ở những giai đoạn đầu có hỗ trợ AI; nhóm đã ghi nhận bước rà soát trên bảng hợp nhất. Chênh lệch count vẫn là thống kê mô tả trên mẫu được chọn, không phải bằng chứng về khác biệt có ý nghĩa thống kê giữa các mô hình. Từng câu có kết quả khác nhau: Transformer giữ nghĩa tốt hơn ở 580, 587 và 865; LSTM gần nghĩa hơn ở 470 và 1259; EnViT5 xử lý câu 580 tốt và giữ đúng số/ngày theo source ở 408/1071, nhưng còn lỗi rõ tại 293 và 1099. Cả ba mô hình đều cần xét reference sai riêng, đặc biệt 293, 408, 1071.

BLEU corpus trên toàn bộ 1.268 câu test là 29,43 cho LSTM Attention và 28,05 cho Transformer. Đây là số liệu toàn tập, không phải thống kê lỗi trên mẫu 50 câu. BLEU đo độ trùng n-gram và không trực tiếp đo độ chính xác ngữ nghĩa. Không thể từ các count trên kết luận khác biệt có ý nghĩa thống kê hoặc mô hình nào tốt hơn trong mọi trường hợp.

## 9. Hạn chế và hướng hoàn thiện

Mẫu được chọn có chủ đích, quota theo độ dài không tỷ lệ với test. Sentence-level BLEU dùng hỗ trợ lấy mẫu, không xác nhận ngữ nghĩa. Các bản chú giải ban đầu có hỗ trợ AI và đã được nhóm rà soát theo bảng xác minh. Tuy nhiên, việc ghi nhận rà soát không đồng nghĩa với phân xử độc lập giữa nhiều người đánh giá; hiện chưa có số đo độ đồng thuận liên đánh giá, và một số câu vẫn cần kiểm tra thêm ngữ cảnh.

Một số reference/source cần kiểm tra riêng: câu 293 source nói Atlantic nhưng reference ghi Thái Bình Dương; câu 408 source là “hundreds of thousands” nhưng reference ghi “hàng ngàn”; câu 1071 source là ngày 11/3/2011 nhưng reference ghi tháng 11; câu 249 reference có thể đổi “down stairs” thành “xuống sàn”; câu 749 source có thể là lỗi transcript “We'll/Well” và reference dịch “non-invasive” thiếu chính xác. Câu 115 reference có thể thêm “hay điều gì khác” ngoài nghĩa nhấn mạnh của `whatsoever`. Các sai khác này không được quy tự động thành lỗi của mô hình.

LSTM/Transformer có **17 câu cần thêm ngữ cảnh**: `82, 115, 299, 394, 470, 580, 607, 829, 865, 875, 935, 1046, 1057, 1071, 1081, 1116, 1259`. Riêng EnViT5 cần review ở **11 câu**: `219, 299, 394, 470, 749, 865, 875, 935, 1057, 1081, 1116`. Nhóm nên xem bài nói/transcript hoặc nhờ người đánh giá song ngữ trước khi dùng nhãn làm kết quả nghiên cứu chính thức.

## 10. Kết luận

Phân tích 50 câu cho thấy mistranslation và omission nổi bật ở LSTM/Transformer; ở EnViT5, `no_clear_error` xuất hiện nhiều nhất, tiếp theo là mistranslation và lexical_choice. Nhóm đã ghi nhận bước rà soát 150 bản dịch trong bảng chú giải hợp nhất, đồng thời giữ lịch sử nguồn gốc nhãn. Khác biệt mô hình, dữ liệu huấn luyện và mức pretrained/fine-tuned khiến BLEU/count không cô lập hiệu ứng kiến trúc. Những trường hợp cần thêm ngữ cảnh và việc chưa đo độ đồng thuận liên đánh giá vẫn là giới hạn cần nêu khi diễn giải kết quả.

### Tái lập

Để tái tạo thống kê và biểu đồ từ các CSV hiện có, chạy lệnh sau trong môi trường dự án:

```bash
.venv/bin/python -m src.evaluation.summarize_t7_error_analysis
```

`translation_error_analysis` chỉ dùng nếu cần tạo lại mẫu gốc; không chạy để tái lập phần mở rộng T7. `integrate_envit5_t7` kiểm tra alignment/annotation binding và không ghi đè artifact tích hợp đã có. `summarize_t7_error_analysis` xác minh source, reference, prediction theo index và SHA-256 với nhãn đã lưu rồi tạo lại thống kê/biểu đồ; không sinh nhãn. `annotate_envit5_t7` chỉ tạo nhãn khi chưa có file annotation và từ chối ghi đè file hiện hữu. Vì vậy, chỉ chạy summarizer khi cần tái tạo thống kê; không chạy annotation creator cho thao tác đó. Không có lệnh nào huấn luyện hoặc chạy inference.
