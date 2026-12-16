# T7 — Thống kê lỗi dịch

Nhãn LSTM/Transformer là bộ reviewed provisional đã lưu; EnViT5 là đề xuất sơ bộ có hỗ trợ AI, chưa được nhóm xác nhận độc lập. Mẫu gồm 50 câu, 50 prediction mỗi mô hình; nhãn đa trị nên tổng tỷ lệ có thể vượt 100%.

| Loại nhãn | LSTM n | LSTM % | Transformer n | Transformer % | EnViT5 n | EnViT5 % |
|---:|---:|---:|---:|---:|---:|---:|
| `omission` | 13 | 26.0% | 15 | 30.0% | 5 | 10.0% |
| `addition` | 0 | 0.0% | 1 | 2.0% | 1 | 2.0% |
| `mistranslation` | 21 | 42.0% | 25 | 50.0% | 10 | 20.0% |
| `lexical_choice` | 11 | 22.0% | 9 | 18.0% | 10 | 20.0% |
| `repetition` | 2 | 4.0% | 4 | 8.0% | 1 | 2.0% |
| `word_order_grammar` | 0 | 0.0% | 2 | 4.0% | 3 | 6.0% |
| `named_entities_numbers` | 2 | 4.0% | 2 | 4.0% | 2 | 4.0% |
| `fluency` | 11 | 22.0% | 11 | 22.0% | 7 | 14.0% |
| `no_clear_error` | 14 | 28.0% | 11 | 22.0% | 26 | 52.0% |

## Theo nhóm độ dài

| Nhóm | Số câu | LSTM có lỗi n (%) | LSTM không lỗi rõ | Transformer có lỗi n (%) | Transformer không lỗi rõ | EnViT5 có lỗi n (%) | EnViT5 không lỗi rõ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| ≤10 | 16 | 7 (43.8%) | 9 | 8 (50.0%) | 8 | 5 (31.2%) | 11 |
| 11–20 | 17 | 12 (70.6%) | 5 | 14 (82.4%) | 3 | 7 (41.2%) | 10 |
| 21–30 | 10 | 10 (100.0%) | 0 | 10 (100.0%) | 0 | 7 (70.0%) | 3 |
| >30 | 7 | 7 (100.0%) | 0 | 7 (100.0%) | 0 | 5 (71.4%) | 2 |

### Số nhãn theo loại và nhóm độ dài

| Nhóm | LSTM | Transformer | EnViT5 |
|---|---|---|---|
| ≤10 | mistranslation: 3, lexical_choice: 3, named_entities_numbers: 1, fluency: 2 | mistranslation: 4, lexical_choice: 3, repetition: 1, named_entities_numbers: 1, fluency: 3 | mistranslation: 2, lexical_choice: 2, named_entities_numbers: 1, fluency: 1 |
| 11–20 | omission: 3, mistranslation: 8, lexical_choice: 3, repetition: 1, fluency: 5 | omission: 3, addition: 1, mistranslation: 10, lexical_choice: 3, repetition: 2, fluency: 5 | omission: 3, mistranslation: 1, lexical_choice: 1, repetition: 1, word_order_grammar: 2, fluency: 2 |
| 21–30 | omission: 4, mistranslation: 5, lexical_choice: 4, repetition: 1, fluency: 4 | omission: 5, mistranslation: 5, lexical_choice: 3, word_order_grammar: 1, fluency: 3 | mistranslation: 3, lexical_choice: 5, fluency: 3 |
| >30 | omission: 6, mistranslation: 5, lexical_choice: 1, named_entities_numbers: 1 | omission: 7, mistranslation: 6, repetition: 1, word_order_grammar: 1, named_entities_numbers: 1 | omission: 2, addition: 1, mistranslation: 4, lexical_choice: 2, word_order_grammar: 1, named_entities_numbers: 1, fluency: 1 |

## Thay đổi giữa hai bộ nhãn

Tập nhãn thay đổi ở 34/100 prediction, trên 22/50 câu; có 59 lần thêm hoặc bỏ một nhãn.

Cần thêm ngữ cảnh ở 17/50 câu: 82, 115, 299, 394, 470, 580, 607, 829, 865, 875, 935, 1046, 1057, 1071, 1081, 1116, 1259.
EnViT5 cần kiểm tra ngữ cảnh ở 11/50 câu: 219, 299, 394, 470, 749, 865, 875, 935, 1057, 1081, 1116.
