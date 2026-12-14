# T7 — Thống kê nhãn sau hai lượt AI

**AI-assisted preliminary analysis; chưa được người đánh giá xác nhận.** Mẫu có 50 câu / 100 predictions. Tỷ lệ tính trên 50 predictions mỗi mô hình; nhãn đa trị nên tổng có thể vượt 100%.

| Nhãn | LSTM n | LSTM % | Transformer n | Transformer % |
|---|---:|---:|---:|---:|
| `omission` | 13 | 26.0% | 15 | 30.0% |
| `addition` | 0 | 0.0% | 1 | 2.0% |
| `mistranslation` | 21 | 42.0% | 25 | 50.0% |
| `lexical_choice` | 11 | 22.0% | 9 | 18.0% |
| `repetition` | 2 | 4.0% | 4 | 8.0% |
| `word_order_grammar` | 0 | 0.0% | 2 | 4.0% |
| `named_entities_numbers` | 2 | 4.0% | 2 | 4.0% |
| `fluency` | 11 | 22.0% | 11 | 22.0% |
| `no_clear_error` | 14 | 28.0% | 11 | 22.0% |

## Theo độ dài

| Nhóm | n câu | LSTM có lỗi n (%) | Transformer có lỗi n (%) | LSTM no_clear_error | Transformer no_clear_error |
|---|---:|---:|---:|---:|---:|
| ≤10 | 16 | 7 (43.8%) | 8 (50.0%) | 9 | 8 |
| 11–20 | 17 | 12 (70.6%) | 14 (82.4%) | 5 | 3 |
| 21–30 | 10 | 10 (100.0%) | 10 (100.0%) | 0 | 0 |
| >30 | 7 | 7 (100.0%) | 7 (100.0%) | 0 | 0 |

### Phân rã số nhãn lỗi theo độ dài

| Nhóm | LSTM: loại nhãn (số lần) | Transformer: loại nhãn (số lần) |
|---|---|---|
| ≤10 | mistranslation 3, lexical_choice 3, named_entities_numbers 1, fluency 2 | mistranslation 4, lexical_choice 3, repetition 1, named_entities_numbers 1, fluency 3 |
| 11–20 | omission 3, mistranslation 8, lexical_choice 3, repetition 1, fluency 5 | omission 3, addition 1, mistranslation 10, lexical_choice 3, repetition 2, fluency 5 |
| 21–30 | omission 4, mistranslation 5, lexical_choice 4, repetition 1, fluency 4 | omission 5, mistranslation 5, lexical_choice 3, word_order_grammar 1, fluency 3 |
| >30 | omission 6, mistranslation 5, lexical_choice 1, named_entities_numbers 1 | omission 7, mistranslation 6, repetition 1, word_order_grammar 1, named_entities_numbers 1 |

## Thay đổi nhãn giữa vòng 1 và vòng 2

Tập nhãn của prediction thay đổi ở **34 / 100** lượt đánh giá, trải trên **22 / 50** câu. Có **59** lần thêm/bỏ một nhãn cụ thể khi so hai tập nhãn.

Cần ngữ cảnh thêm ở **17 / 50** câu: 82, 115, 299, 394, 470, 580, 607, 829, 865, 875, 935, 1046, 1057, 1071, 1081, 1116, 1259.
