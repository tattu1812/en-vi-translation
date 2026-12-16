"""Rebuild the three-model BLEU comparison from saved evaluation artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/evaluation/model_comparison"
MODELS = (
    ("LSTM Attention", ROOT / "results/bleu/lstm_attention_beam5/bleu.json"),
    ("Transformer Encoder–Decoder", ROOT / "results/bleu/transformer3_beam5/bleu.json"),
    ("EnViT5-base fine-tuned", ROOT / "results/evaluation/envit5/eval_test/bleu.json"),
)
GROUPS = (("le_10", "≤10"), ("11_20", "11–20"), ("21_30", "21–30"), ("gt_30", ">30"))


def main() -> None:
    records = []
    for name, path in MODELS:
        data = json.loads(path.read_text(encoding="utf-8"))
        record = {"model": name, "overall": data["overall"]["bleu"]}
        record.update({label: data["by_length"][key]["bleu"] for key, label in GROUPS})
        record["num_sentences"] = data["overall"]["num_sentences"]
        records.append(record)

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["model", "overall", *(label for _, label in GROUPS), "num_sentences"]
    with (OUT / "bleu_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (OUT / "bleu_comparison.json").write_text(
        json.dumps({"source": "saved bleu.json files", "models": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = ["# BLEU comparison on IWSLT15 V3 test", "", "SacreBLEU 2.6.0, tokenizer 13a, case mixed; beam size 5 for all three.", "", "| Model | Overall | ≤10 | 11–20 | 21–30 | >30 | N |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        lines.append("| " + row["model"] + " | " + " | ".join(f"{row[key]:.4f}" for key in ["overall", "≤10", "11–20", "21–30", ">30"]) + f" | {row['num_sentences']} |")
    lines += ["", "EnViT5-base is a pretrained model fine-tuned for this task; LSTM Attention and Transformer Encoder–Decoder were trained from scratch by the group. Differences cannot be attributed to architecture alone. EnViT5 evaluation metadata reports beam=5, CUDA, fp32; environment/hardware and training setup are not controlled against the group runs, so speed and causal fairness comparisons are not warranted.", ""]
    (OUT / "bleu_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(GROUPS))
    for row, color in zip(records, ("#4C78A8", "#F58518", "#54A24B")):
        ax.plot(x, [row[label] for _, label in GROUPS], marker="o", label=row["model"], color=color)
    ax.set_xticks(list(x), [label for _, label in GROUPS])
    ax.set_ylabel("Corpus SacreBLEU")
    ax.set_title("BLEU theo độ dài câu nguồn")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "bleu_by_length.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
