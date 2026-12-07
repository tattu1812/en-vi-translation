# Bàn giao model comparison và attention

Xem [so sánh mô hình](MODEL_COMPARISON_REPORT.md), [attention](ATTENTION_ANALYSIS_REPORT.md), [kiểm chứng](MODEL_ANALYSIS_VERIFICATION.md), [tái lập](MODEL_ANALYSIS_REPRODUCIBILITY.md). Raw token arrays, text và heatmaps đầy đủ nằm ngoài Git để chờ duyệt quyền chia sẻ. Log train thiếu tên GPU và peak training memory; nhóm cho biết không còn log bổ sung.

Đề xuất commit: `feat(trung): add model comparison and attention visualization`; PR title: `Compare LSTM and Transformer and visualize decoder attention`. Reviewer kiểm tra checkpoint SHA, beam/replay alignment, dataset license và training hardware trước khi công bố hình hoặc kết luận timing huấn luyện.

## Phạm vi dự kiến

- `src/evaluation/compare_models.py`, `visualize_attention.py`, `analyze_attention_eos.py`, `render_position_attention.py`.
- `tests/test_compare_models.py`, `test_visualize_attention.py`, `test_attention_eos.py`, `test_position_attention.py`.
- `docs/trung/MODEL_COMPARISON_REPORT.md`, `ATTENTION_ANALYSIS_REPORT.md`, `MODEL_ANALYSIS_REPRODUCIBILITY.md`, `MODEL_ANALYSIS_VERIFICATION.md`, `MODEL_ANALYSIS_HANDOVER.md`, `model_comparison_summary.json`.
- Sáu cặp biểu đồ tổng hợp và chín cặp attention position-only trong `docs/trung/figures/`.

Không đưa checkpoint, dataset, tokenizer artifact, venv, cache, raw predictions, training artifacts, heatmaps chứa dữ liệu test, credentials hoặc WIP M4 vào commit. Quyền công bố heatmaps đầy đủ cần chủ sở hữu dữ liệu và nhóm xác nhận.

## PR description đề xuất

So sánh hai checkpoint đã nghiệm thu trên kết quả A1 và bổ sung công cụ tái lập attention thực của Beam-5 cho ba câu đại diện. Báo cáo bao gồm BLEU theo nhóm độ dài, bootstrap ghép cặp, inference, log train và heatmap Luong cùng cross-attention trung bình/từng head Transformer. Không chạy lại training hoặc full inference. GPU model và peak memory khi training chưa có bằng chứng; heatmap chứa nội dung test chỉ lưu local chờ phê duyệt.

## Reviewer checklist

- Đối chiếu proposal, checkpoint SHA, A1 manifest, tokenizer và test-set checksums.
- Kiểm tra lựa chọn câu, generated-token alignment, beam hypothesis replay, EOS và head averaging.
- Đọc báo cáo, tests, các hình local và xác nhận quyền chia sẻ trước khi đưa dữ liệu hoặc heatmap lên GitHub.
- Giữ kết luận training ở mức PARTIAL vì không còn log GPU lịch sử để kiểm chứng.
- Xác nhận phạm vi staged chỉ gồm các file được phép và không có WIP M4.

## Phân loại artifacts sau nghiệm thu

A: sáu cặp biểu đồ so sánh tổng hợp `figures/model_comparison/`, không chứa source/reference/prediction, đề xuất commit. B: 24 cặp heatmap có token, **PENDING** quyền chia sẻ. C: NPZ và JSON chứa IDs/labels hoặc câu, **LOCAL_ONLY**, chờ duyệt. D: thống kê EOS, verification, manifest và gói review local. ZIP review dành riêng chủ sở hữu, không được hiểu là quyền xuất bản.

Đề xuất commit gồm các file tài liệu, các script và test phân tích, sáu cặp biểu đồ tổng hợp cùng các hình position-only. Không thay training memory bằng inference memory.

Nhóm xác nhận platform Google Colab (TEAM_REPORTED) nhưng phiên đã kết thúc và không còn log GPU bổ sung; training vẫn PARTIAL, không chờ khôi phục số liệu. Bộ hình position-only trong repository được phép review; hình đầy đủ và raw tensor giữ local chờ xác nhận quyền chia sẻ. Demo do trưởng nhóm Đức phụ trách, ngoài phạm vi bàn giao này. Bổ sung script `render_position_attention.py` và test tương ứng vào phạm vi.
