# BLEU comparison on IWSLT15 V3 test

SacreBLEU 2.6.0, tokenizer 13a, case mixed; beam size 5 for all three.

| Model | Overall | ≤10 | 11–20 | 21–30 | >30 | N |
|---|---:|---:|---:|---:|---:|---:|
| LSTM Attention | 29.4322 | 30.7375 | 30.4489 | 29.5868 | 27.8355 | 1268 |
| Transformer Encoder–Decoder | 28.0519 | 28.9588 | 29.1958 | 27.5276 | 27.0369 | 1268 |
| EnViT5-base fine-tuned | 35.3076 | 35.5067 | 36.0679 | 34.9641 | 34.7364 | 1268 |

EnViT5-base is a pretrained model fine-tuned for this task; LSTM Attention and Transformer Encoder–Decoder were trained from scratch by the group. Differences cannot be attributed to architecture alone. EnViT5 evaluation metadata reports beam=5, CUDA, fp32; environment/hardware and training setup are not controlled against the group runs, so speed and causal fairness comparisons are not warranted.
