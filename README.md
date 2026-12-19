# En–Vi Translation

**En–Vi Translation** là dự án dịch máy Anh–Việt sử dụng hai kiến trúc tự triển khai: **Seq2Seq BiLSTM với Luong Attention** và **Transformer Encoder–Decoder**. Hai mô hình được huấn luyện từ đầu trên bộ dữ liệu IWSLT'15 English–Vietnamese, sử dụng chung pipeline xử lý dữ liệu và SentencePiece BPE.

Repository cung cấp mã nguồn tiền xử lý, huấn luyện, giải mã, đánh giá, trực quan hóa attention và giao diện dịch thử bằng Gradio. Dự án cũng triển khai fine-tuning EnViT5-base làm mô hình tham chiếu.

---

## Mục lục

- [Kiến trúc](#kiến-trúc)
- [Trạng thái dự án](#trạng-thái-dự-án)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Quy ước dữ liệu](#quy-ước-dữ-liệu)
- [Kiểm thử](#kiểm-thử)
- [Quy trình đóng góp](#quy-trình-đóng-góp)
- [Tài liệu](#tài-liệu)
- [Hướng phát triển](#hướng-phát-triển)

---

## Kiến trúc

```mermaid
flowchart TD
    A["IWSLT'15 En–Vi"] --> B["Tiền xử lý dữ liệu"]
    B --> C["Train / Validation / Test"]

    C --> D["SentencePiece BPE"]
    D --> E["PyTorch DataLoader"]

    E --> F["BiLSTM + Luong Attention"]
    E --> G["Transformer Encoder–Decoder"]

    C --> H["EnViT5 Tokenizer"]
    H --> I["EnViT5 Fine-tuning"]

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

### Các thành phần

| Thành phần | Mô tả | Mã nguồn |
|---|---|---|
| Data Pipeline | Làm sạch, chuẩn hóa dữ liệu song ngữ | [`scripts/`](scripts/) |
| Tokenizer | SentencePiece BPE và các thí nghiệm tokenizer | [`src/data/`](src/data/), [`notebooks/`](notebooks/) |
| DataLoader | Padding, masking, target shifting | [`src/data/dataloader.py`](src/data/dataloader.py) |
| BiLSTM Attention | Encoder–Decoder, Luong Attention, Input Feeding | [`src/models/lstm_seq2seq.py`](src/models/lstm_seq2seq.py) |
| Transformer | Encoder–Decoder, Multi-Head Attention | [`src/models/transformer.py`](src/models/transformer.py) |
| Training | Huấn luyện, validation, checkpoint | [`src/train.py`](src/train.py) |
| Decoding | Greedy Search, Beam Search | [`src/decoding/`](src/decoding/) |
| Evaluation | BLEU, attention, phân tích lỗi | [`src/evaluation/`](src/evaluation/) |
| EnViT5 | Fine-tuning mô hình pretrained | [`src/finetune_envit5.py`](src/finetune_envit5.py) |
| Demo | Giao diện dịch Anh–Việt bằng Gradio | [`src/demo.py`](src/demo.py) |

## Trạng thái dự án

| Hạng mục | Trạng thái |
|---|---|
| Tiền xử lý dữ liệu IWSLT'15 | Đã triển khai |
| SentencePiece BPE và DataLoader | Đã triển khai |
| Thí nghiệm BPE và Unigram với nhiều kích thước từ vựng | Đã có notebook và artifact |
| Seq2Seq BiLSTM + Luong Attention | Đã triển khai và huấn luyện |
| Transformer Encoder–Decoder | Đã triển khai và huấn luyện |
| Greedy Search và Beam Search | Đã triển khai |
| Ablation Study | Đã có kết quả thực nghiệm |
| Trực quan hóa Attention | Đã triển khai |
| Fine-tuning EnViT5-base | Đã có pipeline và kết quả đánh giá |
| Đánh giá BLEU và phân tích lỗi dịch | Đã có artifact và tài liệu |
| Gradio Demo | Hỗ trợ checkpoint BiLSTM và Transformer |

Các kết quả và biểu đồ thực nghiệm nằm trong [`results/`](results/). Phần phân tích chi tiết được lưu tại [`docs/`](docs/).

## Cấu trúc thư mục

```text
en-vi-translation/
├── src/
│   ├── data/                   # Dataset, tokenizer, DataLoader
│   ├── models/                 # BiLSTM và Transformer
│   ├── decoding/               # Greedy / Beam Search
│   ├── evaluation/             # BLEU, attention, phân tích lỗi
│   ├── train.py                # Huấn luyện hai mô hình chính
│   ├── evaluate.py             # Đánh giá từ checkpoint
│   ├── finetune_envit5.py      # Fine-tuning EnViT5
│   └── demo.py                 # Giao diện Gradio
├── scripts/                    # Tiền xử lý và kiểm tra dữ liệu
├── notebooks/                  # Notebook thực nghiệm
├── tests/                      # Unit test và regression test
├── results/
│   ├── bleu/                   # Kết quả đánh giá
│   ├── evaluation/             # So sánh mô hình
│   ├── analysis/               # Phân tích lỗi dịch
│   ├── figures/                # Biểu đồ và attention map
│   └── tokenizer/              # Thí nghiệm tokenizer
├── docs/                       # Tài liệu dự án
├── requirements.txt
└── README.md
```

## Cài đặt

### Yêu cầu

- Python 3.11–3.13 được khuyến nghị.
- Git và pip.
- Ubuntu, WSL2 hoặc Google Colab.
- PyTorch và các dependencies trong `requirements.txt`.
- GPU CUDA được khuyến nghị khi huấn luyện.

### Các bước

```bash
git clone https://github.com/tattu1812/en-vi-translation.git
cd en-vi-translation

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch pytest
python -m pip install -r requirements.txt
```

Khi huấn luyện bằng GPU, cần cài đặt PyTorch tương thích với phiên bản CUDA của môi trường.

Kiểm tra:

```bash
python -c "import torch, sentencepiece, sacrebleu, sacremoses; print('Dependencies OK')"
```

## Sử dụng

### Kiểm tra dữ liệu

Dữ liệu đã xử lý và tokenizer V3 được lưu tại `src/data/`.

```bash
(cd src/data && sha256sum -c SHA256SUMS)
python -m tests.test_dataloader
```

Để tái tạo pipeline từ dữ liệu gốc, xem [`docs/dataset_manifest.md`](docs/dataset_manifest.md).

### Huấn luyện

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

Kiểm thử nhanh training pipeline:

```bash
python -m src.train --model lstm --dry-run
python -m src.train --model transformer --dry-run
```

Checkpoint và log huấn luyện được lưu trong thư mục cấu hình bởi `--out` và `--name`. Mặc định, các mô hình chính sử dụng thư mục `checkpoints/`.

| File | Chức năng |
|---|---|
| `best.pt` | Checkpoint được chọn theo validation loss |
| `last.pt` | Checkpoint phục vụ resume |
| `metrics.csv` | Log huấn luyện |
| `run_info.json` | Cấu hình và thông tin lần chạy |

Tiếp tục huấn luyện:

```bash
python -m src.train --model lstm --resume
```

Cần sử dụng đúng thư mục run đã lưu khi resume.

### Fine-tune EnViT5

```bash
python -m src.finetune_envit5 \
  --model-name VietAI/envit5-base
```

Pipeline EnViT5 sử dụng tokenizer và trọng số pretrained từ Hugging Face. Có thể tùy chỉnh batch size, số epoch, precision và thư mục lưu checkpoint.

Các tùy chọn:

```bash
python -m src.train --help
python -m src.finetune_envit5 --help
```

### Đánh giá mô hình

Đánh giá BiLSTM:

```bash
python -m src.evaluate \
  --checkpoint checkpoints/lstm/best.pt \
  --method beam \
  --beam-size 5 \
  --split test \
  --output-dir results/bleu/lstm_beam
```

Đánh giá Transformer:

```bash
python -m src.evaluate \
  --checkpoint checkpoints/transformer/best.pt \
  --method beam \
  --beam-size 5 \
  --split test \
  --output-dir results/bleu/transformer_beam
```

Đánh giá EnViT5:

```bash
python -m src.finetune_envit5 \
  --predict test \
  --checkpoint /path/to/envit5/best
```

Các đường dẫn checkpoint ở trên là ví dụ. Cần thay bằng vị trí checkpoint thực tế.

Kết quả đánh giá được xuất thành `predictions.vi` và `bleu.json`.

### Chạy demo

```bash
python -m src.demo \
  --checkpoints-dir checkpoints
```

Demo sử dụng Gradio và mặc định chạy trên cổng `7860`.

Giao diện hỗ trợ chọn mô hình từ các checkpoint được tìm thấy, dịch bằng Greedy hoặc Beam Search và hiển thị Attention Map.

Các checkpoint cần có cấu trúc:

```text
checkpoints/
├── lstm/
│   └── best.pt
└── transformer/
    └── best.pt
```

Tên thư mục run có thể thay đổi. Demo hiện hỗ trợ BiLSTM và Transformer, chưa tích hợp EnViT5.

### Phân tích lỗi dịch T7

T7 đối chiếu **50 câu** lấy từ tập test với **150 bản dịch** của BiLSTM Attention, Transformer và EnViT5. Bảng chú giải hợp nhất là [`results/analysis/t7/t7_error_annotations.csv`](results/analysis/t7/t7_error_annotations.csv); bảng rút gọn dành cho báo cáo là [`t7_report_annotations.csv`](results/analysis/t7/t7_report_annotations.csv). Các bản chú giải theo từng giai đoạn được lưu riêng trong `results/analysis/t7/archive/` để truy vết.

Để kiểm tra dữ liệu và tái tạo thống kê, biểu đồ T7 từ các prediction và nhãn đã lưu:

```bash
python -m pytest -q tests/test_t7_integrity.py
python -m src.evaluation.summarize_t7_error_analysis
```

Lệnh trên **không chạy inference hoặc gán nhãn mới**. Xem [báo cáo T7](docs/T7_TRANSLATION_ERROR_ANALYSIS.md) và [thống kê](results/analysis/t7/t7_error_statistics.md) để biết tiêu chí, ví dụ và giới hạn của tập mẫu.

## Quy ước dữ liệu

Bộ dữ liệu sử dụng là IWSLT'15 English–Vietnamese V3.

| Split | Số cặp câu |
|---|---:|
| Train | 131.000 |
| Validation | 1.553 |
| Test | 1.268 |

Các quy ước chính:

- BiLSTM và Transformer dùng chung SentencePiece BPE V3, vocabulary 8.000 token.
- Token đặc biệt: `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`.
- Các tensor sử dụng `batch_first=True`.
- Padding mask có giá trị `True` tại vị trí PAD.
- Decoder input bắt đầu bằng BOS, decoder target kết thúc bằng EOS.
- Train được shuffle, validation và test giữ nguyên thứ tự.
- Tập test không dùng để huấn luyện hoặc lựa chọn siêu tham số.
- Checkpoint phải tương thích với tokenizer đã sử dụng khi huấn luyện.
- EnViT5 sử dụng tokenizer pretrained riêng.

Không thay đổi thứ tự dữ liệu validation/test hoặc tokenizer khi sử dụng các checkpoint và kết quả đánh giá đã lưu.

## Kiểm thử

Repository có các bài kiểm thử cho DataLoader, tokenizer, mô hình, decoding, BLEU, attention và tính toàn vẹn dữ liệu.

Chạy toàn bộ:

```bash
python -m pytest -q
```

Chạy từng thành phần:

```bash
python -m tests.test_dataloader
python -m tests.test_bleu
python -m tests.test_evaluate
python -m pytest -q tests/test_t7_integrity.py
```

Kiểm tra checksum:

```bash
(cd src/data && sha256sum -c SHA256SUMS)
```

Dry-run và smoke test chỉ phục vụ kiểm tra pipeline, không thay thế kết quả thực nghiệm chính thức.

## Quy trình đóng góp

Trước khi phát triển tính năng mới:

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/ten-tinh-nang
```

Khi chỉnh sửa mô hình hoặc pipeline, cần bảo đảm tương thích với dữ liệu và tokenizer hiện tại. Các thí nghiệm mới nên lưu cấu hình, seed và artifact đánh giá để có thể tái lập.

Kiểm tra trước khi commit:

```bash
python -m pytest -q
git diff --check
git status --short
```

Chỉ stage các file liên quan. Không đưa `.venv`, checkpoint lớn hoặc dữ liệu cục bộ không cần thiết lên repository.

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Dataset Manifest](docs/dataset_manifest.md) | Nguồn dữ liệu và pipeline V3 |
| [BLEU Results](results/bleu/) | Kết quả Greedy, Beam Search và ablation |
| [Model Comparison](results/evaluation/model_comparison/) | So sánh các mô hình |
| [Tokenizer Experiments](results/tokenizer/) | Kết quả thí nghiệm tokenizer |
| [Attention Figures](results/figures/) | Biểu đồ và attention map |
| [T7 Translation Error Analysis](docs/T7_TRANSLATION_ERROR_ANALYSIS.md) | Phân tích lỗi dịch |
| [Notebooks](notebooks/) | Notebook huấn luyện và thực nghiệm |
| [Tests](tests/) | Bộ kiểm thử |

## Hướng phát triển

- Mở rộng đánh giá trên những bộ dữ liệu ngoài IWSLT'15.
- Khảo sát thêm cấu hình Transformer và tokenizer.
- Rà soát thủ công bộ nhãn phân tích lỗi dịch.
- Bổ sung phương pháp đánh giá chất lượng ngữ nghĩa bên cạnh BLEU.
- Tích hợp EnViT5 vào giao diện demo chung.
- Hoàn thiện tài liệu tái lập huấn luyện và đánh giá từ checkpoint.

---

**Đề tài 8 — Dịch máy Anh–Việt: Seq2Seq Attention và Transformer**

Repository: https://github.com/tattu1812/en-vi-translation
