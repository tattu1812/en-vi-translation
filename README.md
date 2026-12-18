# En–Vi Neural Machine Translation

**En–Vi Neural Machine Translation** là dự án dịch máy Anh–Việt, tự triển khai và so sánh hai kiến trúc **Seq2Seq BiLSTM + Luong Attention** và **Transformer Encoder–Decoder** trên bộ dữ liệu IWSLT'15. Hệ thống bao gồm pipeline tiền xử lý dữ liệu, huấn luyện, giải mã, đánh giá BLEU, trực quan hóa attention và phân tích lỗi dịch.

Dự án mở rộng với **EnViT5-base fine-tuned** làm mô hình tham chiếu, nhằm đối chiếu chất lượng dịch của các kiến trúc huấn luyện từ đầu với mô hình pretrained.

> **Kết quả hiện có:** BiLSTM Attention đạt **29,43 BLEU**, Transformer đạt **28,05 BLEU** và EnViT5 fine-tuned đạt **35,31 BLEU** trên tập test IWSLT'15 gồm 1.268 câu. Kết quả sử dụng SacreBLEU 2.6.0 và Beam Search với beam size 5.

---

## Mục lục

- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Trạng thái dự án](#trạng-thái-dự-án)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Quy ước dữ liệu](#quy-ước-dữ-liệu)
- [Đánh giá và kết quả](#đánh-giá-và-kết-quả)
- [Kiểm thử](#kiểm-thử)
- [Quy trình đóng góp](#quy-trình-đóng-góp)
- [Tài liệu](#tài-liệu)
- [Hướng phát triển](#hướng-phát-triển)

---

## Kiến trúc hệ thống

```mermaid
flowchart TD
    A["IWSLT'15 En–Vi"] --> B["Làm sạch và chuẩn hóa dữ liệu"]
    B --> C["Train / Validation / Test"]

    C --> D["SentencePiece BPE 8K"]
    D --> E["PyTorch DataLoader"]

    E --> F["BiLSTM + Luong Attention"]
    E --> G["Transformer Encoder–Decoder"]

    C --> H["EnViT5 Tokenizer"]
    H --> I["Fine-tune EnViT5-base"]

    F --> J["Greedy / Beam Search"]
    G --> J
    I --> K["Beam Search"]

    J --> L["Bản dịch tiếng Việt"]
    K --> L

    L --> M["SacreBLEU"]
    L --> N["Phân tích lỗi dịch"]
    F --> O["Attention Map"]
    G --> O
```

### Các thành phần chính

| Thành phần | Chức năng | Mã nguồn |
|---|---|---|
| Data Pipeline | Làm sạch, chuẩn hóa và chia dữ liệu | [`scripts/`](scripts/) |
| Tokenizer | SentencePiece BPE, vocabulary 8.000 | [`src/data/`](src/data/) |
| DataLoader | Padding, masking, target shifting | [`src/data/dataloader.py`](src/data/dataloader.py) |
| BiLSTM Attention | Seq2Seq với Luong Attention và Input Feeding | [`src/models/lstm_seq2seq.py`](src/models/lstm_seq2seq.py) |
| Transformer | Encoder–Decoder với Multi-Head Attention | [`src/models/transformer.py`](src/models/transformer.py) |
| Training | Huấn luyện, validation và checkpoint | [`src/train.py`](src/train.py) |
| EnViT5 | Fine-tuning mô hình pretrained | [`src/finetune_envit5.py`](src/finetune_envit5.py) |
| Decoding | Greedy Search và Beam Search | [`src/decoding/`](src/decoding/) |
| Evaluation | Corpus BLEU và thống kê kết quả | [`src/evaluation/`](src/evaluation/) |
| Demo | Giao diện dịch Anh–Việt bằng Gradio | [`src/demo.py`](src/demo.py) |

## Trạng thái dự án

| Hạng mục | Đã triển khai | Giới hạn / cần hoàn thiện |
|---|---|---|
| Dữ liệu | IWSLT'15 V3, làm sạch và kiểm tra tính toàn vẹn | Chưa đánh giá trên miền dữ liệu khác |
| Tokenizer | SentencePiece BPE 8.000 token | Chưa có đối chứng đầy đủ với tokenizer mức từ |
| BiLSTM Attention | Encoder–Decoder, Luong Attention, Input Feeding | Có thể thử thêm cấu hình siêu tham số |
| Transformer | Encoder–Decoder 3 lớp, Self-Attention, Cross-Attention | Chưa khảo sát quy mô Transformer lớn hơn |
| Training | Pipeline huấn luyện, validation, checkpoint, resume | Tái lập toàn bộ cần checkpoint và môi trường phù hợp |
| Decoding | Greedy Search và Beam Search | Chưa khảo sát đầy đủ các chiến lược decoding khác |
| EnViT5 | Fine-tuning và đánh giá trên tập test | Chưa tích hợp vào demo Gradio chung |
| Evaluation | BLEU tổng thể, BLEU theo độ dài câu | BLEU chưa phản ánh đầy đủ chất lượng ngữ nghĩa |
| Error Analysis | 50 câu, 150 bản dịch, phân loại lỗi | Nhãn AI-assisted còn cần xác nhận thủ công |
| Demo | Dịch Anh–Việt, lựa chọn checkpoint tương thích | Cần checkpoint local để chạy |

### Kết quả chính

| Mô hình | Training | BLEU | Vai trò |
|---|---|---:|---|
| BiLSTM + Luong Attention | From scratch | **29,43** | Mô hình chính |
| Transformer 3 lớp | From scratch | **28,05** | Mô hình chính |
| EnViT5-base | Fine-tuning | **35,31** | Mô hình tham chiếu |

Hai mô hình chính được huấn luyện từ đầu. EnViT5 sử dụng trọng số pretrained nên kết quả không phải phép so sánh chỉ riêng kiến trúc.

Kết quả và các artifact được lưu tại [`results/bleu/`](results/bleu/) và [`results/evaluation/`](results/evaluation/).

## Cấu trúc thư mục

```text
en-vi-translation/
├── src/
│   ├── data/                 # Dataset, tokenizer, DataLoader
│   ├── models/               # BiLSTM và Transformer
│   ├── decoding/             # Greedy / Beam Search
│   ├── evaluation/           # BLEU, so sánh và phân tích lỗi
│   ├── train.py              # Huấn luyện LSTM / Transformer
│   ├── evaluate.py           # Đánh giá checkpoint
│   ├── finetune_envit5.py    # Fine-tuning EnViT5
│   └── demo.py               # Gradio demo
├── scripts/                  # Tiền xử lý, kiểm tra dữ liệu
├── notebooks/                # Notebook thí nghiệm
├── tests/                    # Unit test và regression test
├── results/
│   ├── bleu/                 # BLEU và prediction
│   ├── evaluation/           # So sánh ba mô hình
│   ├── analysis/t7/          # Translation Error Analysis
│   ├── figures/              # Biểu đồ
│   └── tokenizer/            # Artifact tokenizer
├── docs/                     # Tài liệu nghiên cứu
├── requirements.txt
└── README.md
```

Checkpoint huấn luyện có thể được lưu ngoài GitHub. Các kết quả đánh giá đã lưu có thể được xem trực tiếp mà không cần chạy lại inference.

## Cài đặt

### Yêu cầu

- Python 3.11 trở lên được khuyến nghị
- Git và pip
- PyTorch
- SentencePiece
- SacreBLEU 2.6.0
- Ubuntu, WSL2 hoặc Google Colab
- GPU CUDA được khuyến nghị khi huấn luyện

Kiểm tra môi trường:

```bash
python3 --version
git --version
```

### Các bước

Clone repository:

```bash
git clone https://github.com/tattu1812/en-vi-translation.git
cd en-vi-translation
```

Tạo môi trường ảo:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Cài đặt dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install torch pytest
python -m pip install -r requirements.txt
```

Nếu sử dụng GPU, cài PyTorch theo phiên bản CUDA tương thích.

Kiểm tra cài đặt:

```bash
python -c "import torch, sentencepiece, sacrebleu; print('Dependencies OK')"
```

## Sử dụng

### 1. Kiểm tra dữ liệu

Dữ liệu đã xử lý được lưu tại `src/data/processed/`. Tokenizer dùng chung nằm trong `src/data/tokenizer/`.

Kiểm tra checksum:

```bash
(cd src/data && sha256sum -c SHA256SUMS)
```

Kiểm thử DataLoader:

```bash
python -m tests.test_dataloader
```

### 2. Huấn luyện mô hình

**BiLSTM Attention**

```bash
python -m src.train \
  --model lstm \
  --epochs 30 \
  --batch-size 64
```

**Transformer**

```bash
python -m src.train \
  --model transformer \
  --epochs 30 \
  --batch-size 64
```

**Kiểm thử nhanh training pipeline**

```bash
python -m src.train --model lstm --dry-run
python -m src.train --model transformer --dry-run
```

Dry-run chỉ dùng kiểm tra pipeline, không được sử dụng làm kết quả thực nghiệm.

**Fine-tune EnViT5**

```bash
python -m src.finetune_envit5 \
  --model-name VietAI/envit5-base
```

Để xem đầy đủ tham số:

```bash
python -m src.train --help
python -m src.finetune_envit5 --help
```

### 3. Đánh giá mô hình

Ví dụ đánh giá BiLSTM bằng Beam Search:

```bash
python -m src.evaluate \
  --checkpoint checkpoints/lstm/best.pt \
  --method beam \
  --beam-size 5 \
  --split test \
  --output-dir results/bleu/lstm_beam
```

Đánh giá Transformer bằng cách thay checkpoint tương ứng.

Đánh giá EnViT5 đã fine-tune:

```bash
python -m src.finetune_envit5 \
  --predict test \
  --checkpoint /path/to/finetuned/checkpoint
```

Mỗi lần đánh giá tạo:

| File | Nội dung |
|---|---|
| `predictions.vi` | Một bản dịch tiếng Việt trên mỗi dòng |
| `bleu.json` | Corpus BLEU, BLEU theo độ dài và metadata |

### 4. Chạy giao diện demo

```bash
python -m src.demo \
  --checkpoints-dir checkpoints
```

Demo sử dụng Gradio, hỗ trợ các checkpoint BiLSTM và Transformer tương thích.

Nếu checkpoint không nằm trong thư mục mặc định, thay `--checkpoints-dir` bằng thư mục thực tế.

EnViT5 được đánh giá bằng pipeline riêng, chưa hỗ trợ trực tiếp trong demo chung.

## Quy ước dữ liệu

Dự án sử dụng IWSLT'15 English–Vietnamese V3, với số cặp câu:

| Split | Số cặp câu |
|---|---:|
| Train | 131.000 |
| Validation | 1.553 |
| Test | 1.268 |

**Quy ước bắt buộc:**

- Các mô hình BiLSTM và Transformer sử dụng chung SentencePiece BPE 8.000 token.
- Token IDs: `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`.
- Các tensor sử dụng định dạng `batch_first=True`.
- Padding mask sử dụng `True` tại vị trí PAD.
- Decoder input bắt đầu bằng BOS; decoder target kết thúc bằng EOS.
- Validation và test không được thay đổi thứ tự câu.
- Không sử dụng tập test để huấn luyện hoặc lựa chọn siêu tham số.
- Checkpoint phải tương thích với phiên bản tokenizer đã sử dụng khi huấn luyện.
- EnViT5 sử dụng tokenizer pretrained riêng.

Thay đổi dữ liệu, tokenizer hoặc quy tắc normalization có thể làm cho checkpoint cũ không còn tương thích.

## Đánh giá và kết quả

### Thiết lập BLEU

| Tham số | Giá trị |
|---|---|
| Dataset | IWSLT'15 En–Vi V3 |
| Test set | 1.268 câu |
| Metric | Corpus BLEU |
| SacreBLEU | 2.6.0 |
| Tokenizer | `13a` |
| Case | Mixed |
| Smoothing | `exp` |
| Beam size | 5 |

Signature:

```text
nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
```

### BLEU theo độ dài câu

| Mô hình | ≤10 | 11–20 | 21–30 | >30 |
|---|---:|---:|---:|---:|
| BiLSTM Attention | 30,74 | 30,45 | 29,59 | 27,84 |
| Transformer | 28,96 | 29,20 | 27,53 | 27,04 |
| EnViT5 | 35,51 | 36,07 | 34,96 | 34,74 |

![BLEU theo độ dài câu](results/evaluation/model_comparison/bleu_by_length.png)

### Các thí nghiệm bổ sung

Repository có các kết quả cho những cấu hình sau:

| Thí nghiệm | Artifact |
|---|---|
| LSTM Attention – Greedy | `results/bleu/lstm_attention_greedy/` |
| LSTM Attention – Beam 5 | `results/bleu/lstm_attention_beam5/` |
| LSTM không Attention | `results/bleu/lstm_no_attention_beam5/` |
| Transformer 3 lớp – Greedy | `results/bleu/transformer3_greedy/` |
| Transformer 3 lớp – Beam 5 | `results/bleu/transformer3_beam5/` |
| Transformer 2 lớp – Beam 5 | `results/bleu/transformer2_beam5/` |

Các kết quả này được lưu riêng để phục vụ so sánh phương pháp giải mã và Ablation Study.

### Phân tích lỗi dịch

Dự án phân tích **50 câu test và 150 bản dịch**, phân loại các lỗi như mistranslation, omission, lexical choice, fluency, repetition và named entities.

![Thống kê lỗi dịch](results/analysis/t7/error_type_distribution.png)

Dữ liệu và thống kê:

- [Báo cáo T7](docs/T7_TRANSLATION_ERROR_ANALYSIS.md)
- [Dữ liệu phân tích T7](results/analysis/t7/)
- [Bảng so sánh BLEU](results/evaluation/model_comparison/bleu_comparison.md)

> Nhãn phân tích lỗi hiện là đánh giá sơ bộ có hỗ trợ AI, chưa được nhóm xác nhận thủ công. Các tỷ lệ trong mẫu 50 câu không đại diện cho toàn bộ tập test.

## Kiểm thử

Chạy bộ kiểm thử:

```bash
python -m pytest -q
```

Kiểm thử từng thành phần:

```bash
python -m tests.test_dataloader
python -m tests.test_bleu
python -m tests.test_evaluate
python -m pytest -q tests/test_t7_integrity.py
```

Kiểm tra tính toàn vẹn dữ liệu:

```bash
(cd src/data && sha256sum -c SHA256SUMS)
```

Kết quả kiểm thử pipeline cần được phân biệt với chất lượng bản dịch. Các checkpoint và kết quả smoke test không được dùng thay thế kết quả đánh giá của mô hình đã huấn luyện.

## Quy trình đóng góp

Khi thay đổi mã nguồn hoặc thực nghiệm:

1. Đồng bộ nhánh mới nhất từ repository.
2. Tạo nhánh riêng cho tính năng hoặc thí nghiệm.
3. Giữ tương thích với dữ liệu và tokenizer đã thống nhất.
4. Bổ sung hoặc cập nhật kiểm thử liên quan.
5. Không commit checkpoint, dữ liệu train cục bộ hoặc môi trường `.venv`.
6. Ghi lại cấu hình, seed, phiên bản thư viện và kết quả đánh giá khi bổ sung thí nghiệm.

Ví dụ:

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/experiment-name
```

Sau khi hoàn thành:

```bash
python -m pytest -q
git diff --check
git status --short
```

Chỉ stage các file liên quan, sau đó tạo commit và pull request để nhóm rà soát trước khi hợp nhất.

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Dataset Manifest](docs/dataset_manifest.md) | Thông tin bộ dữ liệu |
| [T7 Translation Error Analysis](docs/T7_TRANSLATION_ERROR_ANALYSIS.md) | Phân tích lỗi dịch ba mô hình |
| [Model Comparison](results/evaluation/model_comparison/) | So sánh BLEU |
| [BLEU Results](results/bleu/) | Prediction và kết quả đánh giá |
| [Source Models](src/models/) | Mã nguồn hai mô hình chính |
| [Tests](tests/) | Unit test và regression test |

## Hướng phát triển

- Xác nhận thủ công các nhãn phân tích lỗi dịch.
- Đánh giá trên các tập dữ liệu và lĩnh vực văn bản khác.
- So sánh thêm tokenizer mức từ và những chiến lược subword khác.
- Nghiên cứu ảnh hưởng của vocabulary size.
- Mở rộng thí nghiệm trên các cấu hình Transformer khác nhau.
- Bổ sung thước đo đánh giá ngữ nghĩa bên cạnh BLEU.
- Tích hợp EnViT5 vào demo và hoàn thiện khả năng tái lập inference.

---

**Đề tài 8 — Dịch máy Anh–Việt: Seq2Seq Attention và Transformer**

Repository: https://github.com/tattu1812/en-vi-translation
