# A1: Greedy versus Beam Search

Using the IWSLT15 tst2013 split (1,268 sentences), the audited LSTM-attention and three-layer Transformer checkpoints were evaluated with identical decoding settings within each pair. Beam size 5 improves corpus SacreBLEU from 27.9145 to 29.4322 for LSTM and from 27.3332 to 28.0519 for Transformer. Measurements use batch size 1, FP32 and one Tesla T4; decode time increases from 43.081 to 158.789 seconds and from 121.148 to 456.739 seconds, respectively.

An independent SacreBLEU 2.6.0 recomputation matches all recorded overall and length-group scores. Paired bootstrap percentile intervals (1,000 resamples, seed 42) for the BLEU difference are [1.070, 1.974] and [0.407, 1.067]. These are supplementary intervals, not p-values. Training provenance is team-confirmed through a user relay, not training-hash verified. These single-run results do not establish an architecture-wide ranking or general GPU speed claim. See [full report](A1_REPORT.md).
