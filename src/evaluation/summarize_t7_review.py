"""Validate and summarize the two AI review rounds for T7.

This script never edits the original sample, predictions, BLEU values, or
either round's review CSV. It writes a joined review artifact, statistics JSON,
and visualizations under results/analysis/t7/.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/analysis/t7"
PHASE1 = OUT / "t7_translation_error_analysis.csv"
ROUND1 = OUT / "t7_ai_error_review.csv"
ROUND2 = OUT / "T7_full_50_sentences_100_translations_review.csv"
ERROR_TYPES = (
    "omission", "addition", "mistranslation", "lexical_choice", "repetition",
    "word_order_grammar", "named_entities_numbers", "fluency",
)
ALLOWED = set(ERROR_TYPES) | {"no_clear_error"}
GROUPS = ("≤10", "11–20", "21–30", ">30")

# Additional source/reference audit note from checking the supplied Vietnamese
# reference against the English source. This annotation does not relabel either
# model and is kept separate from the round-two reviewer fields.
REFERENCE_AUDIT = {
    749: "Reference 'không xâm hạm lẫn nhau' is inaccurate/unnatural for 'non-invasive' (not invasive / không xâm lấn); this is a reference issue, separate from model labels.",
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
        return list(reader.fieldnames), rows


def label_set(value: str, *, index: str, model: str, round_name: str) -> set[str]:
    labels = {x.strip() for x in (value or "").split(";") if x.strip()}
    invalid = labels - ALLOWED
    if invalid:
        raise ValueError(f"Invalid {round_name} labels for {model}, test_index={index}: {sorted(invalid)}")
    if "no_clear_error" in labels and len(labels) > 1:
        raise ValueError(f"no_clear_error cannot be combined with error labels: {model}, {index}")
    return labels


def same_rows(base: list[dict[str, str]], other: list[dict[str, str]], keys: list[str], name: str) -> None:
    if len(base) != 50 or len(other) != 50:
        raise ValueError(f"Expected 50 rows in phase 1 and {name}; got {len(base)} / {len(other)}")
    ids = [r["test_index"] for r in base]
    other_ids = [r["test_index"] for r in other]
    if len(set(ids)) != 50 or len(set(other_ids)) != 50 or ids != other_ids:
        raise ValueError(f"test_index mismatch, duplicate, missing, or order changed in {name}")
    for i, (a, b) in enumerate(zip(base, other)):
        for key in keys:
            if a.get(key) != b.get(key):
                raise ValueError(f"{name} changed {key} at test_index={ids[i]}")


def save_chart(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, metadata={"Title": "AI-assisted preliminary translation error analysis after two review passes"})
    plt.close()


def make_charts(rows: list[dict[str, str]], stats: dict) -> None:
    labels = list(ERROR_TYPES)
    x = np.arange(len(labels))
    width = .38

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [stats["models"]["lstm"]["counts"].get(k, 0) for k in labels], width, label="LSTM Attention", color="#4C78A8")
    ax.bar(x + width / 2, [stats["models"]["transformer"]["counts"].get(k, 0) for k in labels], width, label="Transformer", color="#F58518")
    ax.set_xticks(x, [k.replace("_", "\n") for k in labels])
    ax.set_ylabel("Số prediction có nhãn (n=50 mỗi mô hình)")
    ax.set_title("Tần suất loại lỗi — nhãn AI sau hai lượt, chưa xác nhận thủ công")
    ax.legend()
    ax.set_ylim(bottom=0)
    save_chart(OUT / "reviewed_error_type_counts.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(GROUPS))
    w = .36
    for j, model in enumerate(("lstm", "transformer")):
        vals = [stats["by_length"][g][model]["predictions_with_error"] for g in GROUPS]
        ax.bar(x + (j - .5) * w, vals, w, label="LSTM Attention" if model == "lstm" else "Transformer", color="#4C78A8" if model == "lstm" else "#F58518")
    ax.set_xticks(x, [f"{g}\n(n={stats['by_length'][g]['n']})" for g in GROUPS])
    ax.set_ylabel("Prediction có ≥1 nhãn lỗi")
    ax.set_title("Prediction có lỗi theo độ dài — AI sau hai lượt")
    ax.legend()
    ax.set_ylim(bottom=0)
    save_chart(OUT / "reviewed_error_by_length.png")

    # Heatmap counts each label occurrence (multi-label rows contribute more
    # than one count), stratified by length and model.
    matrix = np.array([
        [stats["by_length"][g][model]["counts"].get(label, 0) for label in labels]
        for model in ("lstm", "transformer") for g in GROUPS
    ])
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(labels)), [x.replace("_", "\n") for x in labels])
    ax.set_yticks(np.arange(8), [f"{m} · {g}" for m in ("LSTM", "Transformer") for g in GROUPS])
    ax.set_title("Số nhãn lỗi theo loại và độ dài — AI sau hai lượt")
    for yi in range(matrix.shape[0]):
        for xi in range(matrix.shape[1]):
            ax.text(xi, yi, str(int(matrix[yi, xi])), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Số nhãn")
    save_chart(OUT / "reviewed_error_label_heatmap_by_length.png")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    vals = [stats["models"][m]["counts"].get("no_clear_error", 0) for m in ("lstm", "transformer")]
    bars = ax.bar(["LSTM Attention", "Transformer"], vals, color=["#4C78A8", "#F58518"])
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Prediction không thấy lỗi rõ (trên 50)")
    ax.set_title("no_clear_error — nhãn AI sau hai lượt")
    ax.set_ylim(0, max(vals, default=0) + 3)
    save_chart(OUT / "reviewed_no_clear_error.png")


def summarize() -> dict:
    base_fields, base = read_csv(PHASE1)
    r1_fields, r1 = read_csv(ROUND1)
    r2_fields, r2 = read_csv(ROUND2)
    if len(base) != 50 or len(r1) != 50 or len(r2) != 50:
        raise ValueError(f"Expected exactly 50 rows in each CSV, got {len(base)}, {len(r1)}, {len(r2)}")
    if len({r["test_index"] for r in r2}) != 50:
        raise ValueError("Round-two CSV has duplicate or missing test_index")
    key_fields = ["test_index", "length_group", "source_en", "reference_vi", "lstm_prediction", "transformer_prediction", "lstm_sentence_bleu", "transformer_sentence_bleu"]
    same_rows(base, r1, base_fields, "round one")
    same_rows(base, r2, base_fields, "round two")
    same_rows(r1, r2, key_fields, "round-one/round-two comparison")

    r1_by_id = {r["test_index"]: r for r in r1}
    for row in r2:
        for key in r1_fields:
            if row.get(key) != r1_by_id[row["test_index"]].get(key):
                raise ValueError(f"Round-two file altered round-one field {key} at index {row['test_index']}")

    changes = []
    added_labels = Counter()
    removed_labels = Counter()
    changes_by_model = Counter()
    counts: dict[str, Counter] = {m: Counter() for m in ("lstm", "transformer")}
    by_length: dict[str, dict] = {g: {"n": 0, "lstm": {"counts": Counter(), "predictions_with_error": 0}, "transformer": {"counts": Counter(), "predictions_with_error": 0}} for g in GROUPS}
    shared = Counter()
    row_labels: dict[str, dict[int, set[str]]] = {m: {} for m in ("lstm", "transformer")}
    for row in r2:
        idx = int(row["test_index"])
        group = row["length_group"]
        if group not in GROUPS:
            raise ValueError(f"Invalid length group {group} at index {idx}")
        by_length[group]["n"] += 1
        pair_tags = {}
        for model in ("lstm", "transformer"):
            col = f"reviewed_{model}_error_types"
            tags = label_set(row.get(col, ""), index=str(idx), model=model, round_name="round-two")
            if not tags:
                raise ValueError(f"Missing round-two labels at test_index={idx}, model={model}")
            if not row.get(f"reviewed_{model}_evidence", "").strip():
                raise ValueError(f"Missing evidence for round-two label at index={idx}, model={model}")
            counts[model].update(tags)
            by_length[group][model]["counts"].update(tags)
            if tags != {"no_clear_error"}:
                by_length[group][model]["predictions_with_error"] += 1
            row_labels[model][idx] = tags
            pair_tags[model] = tags
            old = label_set(r1_by_id[row["test_index"]].get(f"{model}_ai_error_types", ""), index=str(idx), model=model, round_name="round-one")
            if old != tags:
                changes.append({"test_index": idx, "model": model, "round1": sorted(old), "round2": sorted(tags)})
                changes_by_model[model] += 1
                added_labels.update(tags - old)
                removed_labels.update(old - tags)
        for label in (pair_tags["lstm"] & pair_tags["transformer"]) - {"no_clear_error"}:
            shared[label] += 1

    if any(row.get("review_provenance") != "independent_assistant_review;not_human_verified" or row.get("review_status") != "provisional" for row in r2):
        raise ValueError("Round-two provenance/status does not consistently mark AI preliminary, not human verified")
    context_rows = [int(r["test_index"]) for r in r2 if r.get("review_context_needed", "").lower() == "yes"]
    if any(r.get("review_context_needed", "").lower() not in {"yes", "no"} for r in r2):
        raise ValueError("review_context_needed must be yes/no for every row")

    model_stats = {}
    for model in ("lstm", "transformer"):
        model_stats[model] = {
            "n_predictions": 50,
            "counts": dict(counts[model]),
            "percent_of_50": {k: round(v * 2, 1) for k, v in counts[model].items()},
            "predictions_with_any_error": 50 - counts[model].get("no_clear_error", 0),
            "no_clear_error": counts[model].get("no_clear_error", 0),
        }
    clean_by_group = {}
    for group in GROUPS:
        clean_by_group[group] = {m: by_length[group][m]["counts"].get("no_clear_error", 0) for m in ("lstm", "transformer")}
        for model in ("lstm", "transformer"):
            by_length[group][model]["percent_with_error"] = round(100 * by_length[group][model]["predictions_with_error"] / by_length[group]["n"], 1) if by_length[group]["n"] else 0
            by_length[group][model]["counts"] = dict(by_length[group][model]["counts"])
    stats = {
        "status": "AI-assisted preliminary analysis after two review passes; not human-confirmed",
        "n_sentences": 50,
        "n_predictions": 100,
        "review_context_needed_count": len(context_rows),
        "review_context_needed_indices": context_rows,
        "round1_to_round2_changed_prediction_label_sets": len(changes),
        "round1_to_round2_changed_unique_sentences": len({c["test_index"] for c in changes}),
        "round1_to_round2_changed_by_model": dict(changes_by_model),
        "round1_to_round2_label_additions": dict(added_labels),
        "round1_to_round2_label_removals": dict(removed_labels),
        "round1_to_round2_label_membership_change_events": sum(added_labels.values()) + sum(removed_labels.values()),
        "round1_to_round2_changes": changes,
        "models": model_stats,
        "by_length": by_length,
        "same_sentence_shared_error_label_counts": dict(shared),
        "no_clear_error_by_model": {m: model_stats[m]["no_clear_error"] for m in model_stats},
    }

    # Preserve all phase-one/round-one columns as supplied in round two, then
    # append the independently reviewed evidence and explicit audit annotation.
    integrated_fields = list(r2_fields)
    if "additional_reference_audit_note" not in integrated_fields:
        integrated_fields.append("additional_reference_audit_note")
    integrated = []
    for row in r2:
        rec = dict(row)
        rec["additional_reference_audit_note"] = REFERENCE_AUDIT.get(int(row["test_index"]), "")
        integrated.append(rec)
    with (OUT / "t7_integrated_error_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=integrated_fields)
        writer.writeheader(); writer.writerows(integrated)
    (OUT / "t7_reviewed_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_stats_markdown(stats)
    make_charts(integrated, stats)
    return stats


def write_stats_markdown(stats: dict) -> None:
    labels = (*ERROR_TYPES, "no_clear_error")
    lines = [
        "# T7 — Thống kê nhãn sau hai lượt AI",
        "",
        "**AI-assisted preliminary analysis; chưa được người đánh giá xác nhận.** Mẫu có 50 câu / 100 predictions. Tỷ lệ tính trên 50 predictions mỗi mô hình; nhãn đa trị nên tổng có thể vượt 100%.",
        "",
        "| Nhãn | LSTM n | LSTM % | Transformer n | Transformer % |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in labels:
        a = stats["models"]["lstm"]["counts"].get(label, 0)
        b = stats["models"]["transformer"]["counts"].get(label, 0)
        lines.append(f"| `{label}` | {a} | {a / 50 * 100:.1f}% | {b} | {b / 50 * 100:.1f}% |")
    lines += [
        "",
        "## Theo độ dài",
        "",
        "| Nhóm | n câu | LSTM có lỗi n (%) | Transformer có lỗi n (%) | LSTM no_clear_error | Transformer no_clear_error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        item = stats["by_length"][group]
        lines.append(
            f"| {group} | {item['n']} | {item['lstm']['predictions_with_error']} ({item['lstm']['percent_with_error']:.1f}%) "
            f"| {item['transformer']['predictions_with_error']} ({item['transformer']['percent_with_error']:.1f}%) "
            f"| {item['lstm']['counts'].get('no_clear_error', 0)} | {item['transformer']['counts'].get('no_clear_error', 0)} |"
        )
    lines += [
        "",
        "### Phân rã số nhãn lỗi theo độ dài",
        "",
        "| Nhóm | LSTM: loại nhãn (số lần) | Transformer: loại nhãn (số lần) |",
        "|---|---|---|",
    ]
    for group in GROUPS:
        item = stats["by_length"][group]
        cells = []
        for model in ("lstm", "transformer"):
            cells.append(", ".join(f"{k} {item[model]['counts'][k]}" for k in ERROR_TYPES if item[model]["counts"].get(k, 0)) or "không có nhãn lỗi")
        lines.append(f"| {group} | {cells[0]} | {cells[1]} |")
    lines += [
        "",
        "## Thay đổi nhãn giữa vòng 1 và vòng 2",
        "",
        f"Tập nhãn của prediction thay đổi ở **{stats['round1_to_round2_changed_prediction_label_sets']} / 100** lượt đánh giá, trải trên **{stats['round1_to_round2_changed_unique_sentences']} / 50** câu. Có **{stats['round1_to_round2_label_membership_change_events']}** lần thêm/bỏ một nhãn cụ thể khi so hai tập nhãn.",
        "",
        f"Cần ngữ cảnh thêm ở **{stats['review_context_needed_count']} / 50** câu: " + ", ".join(map(str, stats["review_context_needed_indices"])) + ".",
        "",
    ]
    (OUT / "t7_reviewed_statistics_tables.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    stats = summarize()
    print(f"PASS: {stats['n_sentences']} sentences / {stats['n_predictions']} predictions; changed judgments={stats['round1_to_round2_changed_prediction_label_sets']} over {stats['round1_to_round2_changed_unique_sentences']} sentences")
    for model, values in stats["models"].items():
        print(f"{model}: {values['counts']}; no_clear_error={values['no_clear_error']}")
    print(f"Context needed: {stats['review_context_needed_count']} rows")


if __name__ == "__main__":
    main()
