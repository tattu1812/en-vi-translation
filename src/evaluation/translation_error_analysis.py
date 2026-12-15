"""Select and validate a reproducible T7 sentence sample."""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sacrebleu.metrics import BLEU

from src.data.text_normalization import normalize_text

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "results/analysis/t7"
LENGTH_GROUPS = (
    ("≤10", 1, 10),
    ("11–20", 11, 20),
    ("21–30", 21, 30),
    (">30", 31, float("inf")),
)
SAMPLE_QUOTAS = {"≤10": 16, "11–20": 17, "21–30": 10, ">30": 7}
RANDOM_SEED = 42
TEST_SIZE = 1268
SAMPLE_SIZE = 50


def read_lines(path: Path) -> list[str]:
    """Read a UTF-8 text file as one sentence per line."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8").splitlines()


def get_length_group(source: str) -> str:
    word_count = len(source.split())
    for group, minimum, maximum in LENGTH_GROUPS:
        if minimum <= word_count <= maximum:
            return group
    raise ValueError(f"Empty source sentence or unsupported length: {source!r}")


def calculate_sentence_bleu(predictions: list[str], references: list[str]) -> list[float]:
    """Calculate SacreBLEU sentence scores for sample selection only."""
    metric = BLEU(
        tokenize="13a",
        lowercase=False,
        smooth_method="exp",
        effective_order=True,
    )
    return [
        metric.sentence_score(prediction, [reference]).score
        for prediction, reference in zip(predictions, references)
    ]


def select_sample_indices(
    sources: list[str], lstm_scores: list[float], transformer_scores: list[float]
) -> list[int]:
    """Select by source length and paired score quadrants using a fixed seed."""
    lstm_median = sorted(lstm_scores)[len(lstm_scores) // 2]
    transformer_median = sorted(transformer_scores)[len(transformer_scores) // 2]
    strata: dict[tuple[str, int], list[int]] = {}

    for index, source in enumerate(sources):
        group = get_length_group(source)
        quadrant = int(lstm_scores[index] >= lstm_median)
        quadrant += 2 * int(transformer_scores[index] >= transformer_median)
        strata.setdefault((group, quadrant), []).append(index)

    random_generator = random.Random(RANDOM_SEED)
    for indices in strata.values():
        random_generator.shuffle(indices)

    selected_indices = []
    for group, _, _ in LENGTH_GROUPS:
        quota_remaining = SAMPLE_QUOTAS[group]
        while quota_remaining:
            selected_in_cycle = False
            for quadrant in (3, 1, 2, 0):
                candidates = strata.get((group, quadrant), [])
                if candidates and quota_remaining:
                    selected_indices.append(candidates.pop())
                    quota_remaining -= 1
                    selected_in_cycle = True
            if not selected_in_cycle:
                raise ValueError(f"Unable to satisfy the sample quota for {group}")

    return sorted(selected_indices)


def create_sample_figures(rows: list[dict[str, str]], output_dir: Path) -> None:
    """Save the sample length and sentence-BLEU figures."""
    group_counts = Counter(row["length_group"] for row in rows)
    group_labels = [group[0] for group in LENGTH_GROUPS]

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(group_labels, [group_counts[label] for label in group_labels], color="#4C78A8")
    axis.set_xlabel("Số từ trong source")
    axis.set_ylabel("Số câu")
    axis.set_title("Phân bố mẫu phân tích theo độ dài")
    axis.set_ylim(bottom=0)
    figure.tight_layout()
    figure.savefig(output_dir / "sample_length_distribution.png", dpi=180)
    plt.close(figure)

    score_differences = [
        float(row["lstm_sentence_bleu"]) - float(row["transformer_sentence_bleu"])
        for row in rows
    ]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(score_differences, bins=12, color="#72B7B2", edgecolor="white")
    axis.axvline(0, color="#333333", linewidth=1)
    axis.set_xlabel("LSTM − Transformer sentence BLEU (điểm)")
    axis.set_ylabel("Số câu")
    axis.set_title("Chênh lệch sentence-level BLEU trong mẫu")
    figure.tight_layout()
    figure.savefig(output_dir / "sentence_bleu_difference.png", dpi=180)
    plt.close(figure)


def validate_test_alignment(
    sources: list[str],
    references: list[str],
    lstm_predictions: list[str],
    transformer_predictions: list[str],
    source_path: Path,
    reference_path: Path,
    lstm_path: Path,
    transformer_path: Path,
) -> None:
    """Check line counts and raw-to-processed source/reference order."""
    streams = (sources, references, lstm_predictions, transformer_predictions)
    paths = (source_path, reference_path, lstm_path, transformer_path)
    counts = [len(stream) for stream in streams]
    if len(set(counts)) != 1:
        details = ", ".join(f"{path}={count}" for path, count in zip(paths, counts))
        raise ValueError(f"Alignment check failed: {details}")
    if len(sources) != TEST_SIZE:
        raise ValueError(f"Expected {TEST_SIZE} test rows; found {len(sources)}")
    if any(not sentence.strip() for stream in streams for sentence in stream):
        raise ValueError("Alignment check failed: an input contains an empty sentence")

    raw_source_path = ROOT / "src/data/raw/tst2013.en"
    raw_reference_path = ROOT / "src/data/raw/tst2013.vi"
    raw_sources = read_lines(raw_source_path)
    raw_references = read_lines(raw_reference_path)
    if len(raw_sources) != len(sources) or len(raw_references) != len(references):
        raise ValueError("Raw and processed tst2013 files have different row counts")

    normalized_sources = [normalize_text(text, "en") for text in raw_sources]
    normalized_references = [normalize_text(text, "vi") for text in raw_references]
    if normalized_sources != sources or normalized_references != references:
        raise ValueError("Raw-to-processed tst2013 content or row order does not match")


def create_sample(args: argparse.Namespace) -> list[dict[str, str]]:
    source_path = Path(args.sources)
    reference_path = Path(args.references)
    lstm_path = Path(args.lstm)
    transformer_path = Path(args.transformer)
    output_dir = Path(args.output_dir)

    sources = read_lines(source_path)
    references = read_lines(reference_path)
    lstm_predictions = read_lines(lstm_path)
    transformer_predictions = read_lines(transformer_path)
    validate_test_alignment(
        sources,
        references,
        lstm_predictions,
        transformer_predictions,
        source_path,
        reference_path,
        lstm_path,
        transformer_path,
    )

    lstm_scores = calculate_sentence_bleu(lstm_predictions, references)
    transformer_scores = calculate_sentence_bleu(transformer_predictions, references)
    selected_indices = select_sample_indices(sources, lstm_scores, transformer_scores)
    if len(selected_indices) != SAMPLE_SIZE or len(set(selected_indices)) != SAMPLE_SIZE:
        raise AssertionError(f"Expected {SAMPLE_SIZE} unique sample indices")

    records = []
    for index in selected_indices:
        records.append(
            {
                "test_index": str(index),
                "length_group": get_length_group(sources[index]),
                "source_en": sources[index],
                "reference_vi": references[index],
                "lstm_prediction": lstm_predictions[index],
                "transformer_prediction": transformer_predictions[index],
                "lstm_sentence_bleu": f"{lstm_scores[index]:.4f}",
                "transformer_sentence_bleu": f"{transformer_scores[index]:.4f}",
                "lstm_error_types": "",
                "transformer_error_types": "",
                "lstm_error_notes": "CHƯA ĐÁNH GIÁ THỦ CÔNG",
                "transformer_error_notes": "CHƯA ĐÁNH GIÁ THỦ CÔNG",
                "needs_review": "true",
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = output_dir / "t7_translation_error_analysis.csv"
    with sample_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    create_sample_figures(records, output_dir)

    print(f"PASS alignment: {TEST_SIZE} rows; raw and processed source/reference order matches")
    sample_distribution = Counter(row["length_group"] for row in records)
    print(f"PASS sample: {SAMPLE_SIZE} unique rows; {dict(sample_distribution)}")
    print(f"Wrote {sample_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", default=str(ROOT / "src/data/processed/test.en"))
    parser.add_argument("--references", default=str(ROOT / "src/data/processed/test.vi"))
    parser.add_argument(
        "--lstm",
        default=str(ROOT / "results/bleu/lstm_attention_beam5/predictions.vi"),
    )
    parser.add_argument(
        "--transformer",
        default=str(ROOT / "results/bleu/transformer3_beam5/predictions.vi"),
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    create_sample(parser.parse_args())


if __name__ == "__main__":
    main()
