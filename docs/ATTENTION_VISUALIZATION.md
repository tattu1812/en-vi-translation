# Attention visualizations

The existing [position-only plots](../results/figures/attention_positions/) show the IWSLT15 test-set analysis. They preserve the experimental results without showing sentence text.

The [word-level plots](../results/figures/attention_words/) are illustrative examples generated from three newly authored English sentences. They use the actual LSTM and Transformer checkpoints and Beam Search 5, and are not IWSLT15 test results. They do not replace A1, BLEU, or EOS statistics. Word-level figures for the IWSLT15 test set remain local because redistribution rights have not been verified.

The source sentences are defined in `src/evaluation/public_attention_examples.py`, which rejects exact matches against all available train, validation, and test English lines. Attention is extracted by replaying the selected beam hypothesis with BOS as decoder input; EOS is retained as a separate label and padding is omitted. LSTM uses Luong attention; Transformer uses cross-attention from the last decoder layer, averaged over heads for the model comparison, with individual heads also shown.

For each target word, token attention is averaged over its target subwords; attention is summed over the source subwords belonging to each source word. Each row is checked against one, without additional normalization. The color scale is shared and fixed at 0–1.

Reproduce with the existing tokenizer, data splits, and checkpoints:

```powershell
python -m src.evaluation.public_attention_examples --lstm <lstm-best.pt> --transformer <transformer-best.pt> --output <empty-output-directory>
```

Each length has comparison, LSTM, Transformer mean, and four Transformer head plots in PNG and PDF. The code verifies checkpoint SHA-256 values against those used by the existing attention pipeline.
