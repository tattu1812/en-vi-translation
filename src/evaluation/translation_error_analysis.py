"""Reproducible T7 sample and review-sheet generator (no inference)."""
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
DEFAULT_OUTPUT = ROOT / "results/analysis/t7"
GROUPS = (("≤10", 1, 10), ("11–20", 11, 20), ("21–30", 21, 30), (">30", 31, float("inf")))
QUOTAS = {"≤10": 16, "11–20": 17, "21–30": 10, ">30": 7}
SEED = 42


def lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8").splitlines()


def length_group(source: str) -> str:
    n = len(source.split())
    for name, low, high in GROUPS:
        if low <= n <= high:
            return name
    raise ValueError(f"Empty source sentence or unsupported length: {source!r}")


def sentence_bleus(predictions: list[str], references: list[str]) -> list[float]:
    metric = BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=True)
    return [metric.sentence_score(p, [r]).score for p, r in zip(predictions, references)]


def select_indices(sources: list[str], lb: list[float], tb: list[float]) -> list[int]:
    """Length-stratified sample, round-robin across paired BLEU median quadrants.

    BLEU quadrants are merely a diversity aid (high/high, LSTM-only high,
    Transformer-only high, low/low); they are not semantic judgments.
    """
    med_l, med_t = sorted(lb)[len(lb) // 2], sorted(tb)[len(tb) // 2]
    buckets: dict[tuple[str, int], list[int]] = {}
    for i, src in enumerate(sources):
        g = length_group(src)
        q = int(lb[i] >= med_l) + 2 * int(tb[i] >= med_t)
        buckets.setdefault((g, q), []).append(i)
    rng = random.Random(SEED)
    for values in buckets.values():
        rng.shuffle(values)
    selected: list[int] = []
    for group, _, _ in GROUPS:
        remaining = QUOTAS[group]
        # Cycle through the four paired-score quadrants, replenishing neither
        # already-selected examples nor empty strata.
        while remaining:
            progressed = False
            for q in (3, 1, 2, 0):
                bucket = buckets.get((group, q), [])
                if bucket and remaining:
                    selected.append(bucket.pop())
                    remaining -= 1
                    progressed = True
            if not progressed:
                raise ValueError(f"Cannot satisfy sample quota for length group {group}")
    return sorted(selected)


def make_plots(rows: list[dict[str, str]], out: Path) -> None:
    counts = Counter(r["length_group"] for r in rows)
    labels = [g[0] for g in GROUPS]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, [counts[x] for x in labels], color="#4C78A8")
    ax.set(xlabel="Số từ nguồn (English)", ylabel="Số câu", title="Phân bố 50 câu được chọn")
    ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(out / "selected_by_length.png", dpi=180); plt.close(fig)

    deltas = [float(r["lstm_sentence_bleu"]) - float(r["transformer_sentence_bleu"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(deltas, bins=12, color="#72B7B2", edgecolor="white")
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set(xlabel="LSTM − Transformer sentence BLEU (điểm)", ylabel="Số câu", title="Chênh lệch sentence-level BLEU trong mẫu")
    fig.tight_layout(); fig.savefig(out / "sentence_bleu_difference.png", dpi=180); plt.close(fig)


def run(args: argparse.Namespace) -> list[dict[str, str]]:
    source_path, reference_path = Path(args.sources), Path(args.references)
    sources, refs = lines(source_path), lines(reference_path)
    lstm, transformer = lines(Path(args.lstm)), lines(Path(args.transformer))
    paths = [source_path, reference_path, Path(args.lstm), Path(args.transformer)]
    counts = [len(v) for v in (sources, refs, lstm, transformer)]
    if len(set(counts)) != 1:
        raise ValueError("Alignment check failed: line counts differ: " + ", ".join(f"{p}={n}" for p, n in zip(paths, counts)))
    if len(sources) != 1268:
        raise ValueError(f"Expected tst2013 V3 to have 1,268 rows; got {len(sources)}")
    if any(not s.strip() for stream in (sources, refs, lstm, transformer) for s in stream):
        raise ValueError("Alignment check failed: an input contains an empty row")

    # The raw IWSLT files are tokenized; normalize them and prove that V3 kept
    # each test pair in the original order.
    raw_src = lines(ROOT / "src/data/raw/tst2013.en")
    raw_ref = lines(ROOT / "src/data/raw/tst2013.vi")
    if len(raw_src) != len(sources) or len(raw_ref) != len(refs):
        raise ValueError("Raw tst2013 and processed test have different row counts")
    normalized_src = [normalize_text(x, "en") for x in raw_src]
    normalized_ref = [normalize_text(x, "vi") for x in raw_ref]
    if normalized_src != sources or normalized_ref != refs:
        bad = next((i for i, (a, b) in enumerate(zip(normalized_src, sources)) if a != b), None)
        if bad is None:
            bad = next((i for i, (a, b) in enumerate(zip(normalized_ref, refs)) if a != b), None)
        raise ValueError(f"Raw-to-processed row alignment/content mismatch at test index {bad}")

    lb, tb = sentence_bleus(lstm, refs), sentence_bleus(transformer, refs)
    selected = select_indices(sources, lb, tb)
    if len(selected) != 50 or len(set(selected)) != 50:
        raise AssertionError("Sample must contain exactly 50 unique rows")
    records = []
    for i in selected:
        records.append({
            "test_index": str(i), "length_group": length_group(sources[i]),
            "source_en": sources[i], "reference_vi": refs[i],
            "lstm_prediction": lstm[i], "transformer_prediction": transformer[i],
            "lstm_sentence_bleu": f"{lb[i]:.4f}", "transformer_sentence_bleu": f"{tb[i]:.4f}",
            "lstm_error_types": "", "transformer_error_types": "",
            "lstm_error_notes": "CHƯA ĐÁNH GIÁ THỦ CÔNG", "transformer_error_notes": "CHƯA ĐÁNH GIÁ THỦ CÔNG",
            "needs_review": "true",
        })
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "t7_translation_error_analysis.csv"
    fields = list(records[0])
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    make_plots(records, out)
    print(f"PASS alignment: {len(sources)} rows; raw tst2013 normalized rows match processed source/reference in order")
    print(f"PASS sample: 50 unique rows; groups {dict(Counter(r['length_group'] for r in records))}")
    print(f"Wrote {csv_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", default=str(ROOT / "src/data/processed/test.en"))
    parser.add_argument("--references", default=str(ROOT / "src/data/processed/test.vi"))
    parser.add_argument("--lstm", default=str(ROOT / "results/bleu/lstm_attention_beam5/predictions.vi"))
    parser.add_argument("--transformer", default=str(ROOT / "results/bleu/transformer3_beam5/predictions.vi"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
