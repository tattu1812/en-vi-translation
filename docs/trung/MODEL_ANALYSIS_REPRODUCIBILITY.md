# Tái lập model analysis

Chạy ở checkout sạch của Git SHA `113cccf8f565adacc0e921e73da7e07bab906c7c`; không train. Cài dependencies theo repository cùng SacreBLEU 2.6.0. Nhận checkpoint và A1 predictions qua kênh riêng tư được phép.

```powershell
python -m src.evaluation.compare_models --a1-results $A1Full --lstm-training $LSTMLogs --transformer-training $TransformerLogs --output $ComparisonOut
python -m src.evaluation.visualize_attention --lstm $LSTMCheckpoint --transformer $TransformerCheckpoint --a1-results $A1Full --output $AttentionOut
```

Chạy CPU mặc định, output phải là thư mục mới/rỗng; script không ghi đè. Attention output chứa raw text/token IDs nên không đưa lên Git chưa được duyệt. Mỗi NPZ chứa attention và token IDs; JSON chứa nhãn, checkpoint SHA, commit, config, so sánh A1 và chính sách special token. Cột source EOS được giữ; không renormalize. LSTM `(T,S)` và Transformer `(4,T,S)`. Kiểm checksums trong thư mục kết quả.

## Thống kê EOS từ artifacts đã lưu

```powershell
python -m src.evaluation.analyze_attention_eos --attention-dir $AttentionOut --tokenizer $Tokenizer --output $NewEosJson
```

Script từ chối ghi đè, xác minh special IDs, source/target labels, shape, tổng hàng và A1 match; không chạy model. Phần vẽ lại grid 4 head gọi `fig_heads` với mảng `[4,T,S]` và nhãn trong metadata; không sửa weights.

```powershell
python -m src.evaluation.render_position_attention --attention-dir $AttentionOut --output $NewPositionFigureDir
```

Các hình position-only không chứa nhãn văn bản hoặc token ID. Giữ riêng NPZ đầu vào; không đăng kèm metadata riêng tư.
