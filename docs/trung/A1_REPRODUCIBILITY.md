# Tái lập A1

Base source lịch sử `bc1b31d100baf0f55a49154ee785c18489f3685f`; script A1 dùng trong thực nghiệm có SHA `86012cead647bce6760fc285c750789ac28a5a7db228ad5bdb1497caedd657e0`. Dùng notebook Kaggle đã làm sạch, `docs/trung/A1_KAGGLE_GUIDE.md`, hai `best.pt` đã kiểm hash và private dataset. Ghi nhận provenance TEAM_CONFIRMED, không gán HASH_VERIFIED. Chỉ chạy full khi được cấp quyền và bật xác nhận.

Script thực nghiệm kiểm tra `git rev-parse HEAD` phải chính xác bằng SHA lịch sử, nên gọi trực tiếp script từ checkout A1 sau commit hoặc từ `main` mới sẽ bị từ chối có chủ đích. Notebook xử lý điều này bằng cách clone checkout sạch ở SHA lịch sử rồi overlay bundle A1 đã ghim hash; không sửa guard hoặc SHA để che giấu nguồn gốc thực nghiệm.

Để tính lại BLEU không inference: checkout base với line endings LF, cài SacreBLEU 2.6.0 và NumPy, đặt các biến PowerShell thành đường dẫn thực tế rồi chạy:

```powershell
python -m src.evaluation.verify_a1_artifacts --results $FullResultDir --source $SourceFile --reference $ReferenceFile --tokenizer $TokenizerFile --output $VerificationDir --bootstrap-samples 1000 --seed 42
```

Hoặc kiểm một file bằng `python -m src.evaluation.bleu --predictions $PredictionFile --sources $SourceFile --references $ReferenceFile --output $VerificationFile`.

Kiểm SHA `test.en` = `6dc5b36ff4196f314f073d7598972e83aad93b9a6ed654b8b104bb49520ac7b5`, `test.vi` = `a673b0eaab7a218a136e4ad592ae4450aedb25868dd40912a8b7c409a8d05d75`, tokenizer model = `9097b0a9d3328768ffafb0e193858976d2c71d6cf23bf3dc654ff216bee392cf`. Không sửa data. Signature trong báo cáo nghiệm thu; so 4 chữ số với tolerance 0,0001. Bootstrap là phân tích bổ sung seed 42, 1.000 resamples có ghép cặp, không phải lặp training. Dùng `BLEU._extract_corpus_statistics` của SacreBLEU 2.6.0; đây là API nội bộ nên cần ghim phiên bản.
