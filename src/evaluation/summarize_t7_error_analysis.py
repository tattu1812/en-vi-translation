"""Validate annotation tables and summarize T7 translation errors."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results/analysis/t7"
SAMPLE_PATH = OUTPUT_DIR / "t7_translation_error_analysis.csv"
THREE_MODEL_SAMPLE_PATH = OUTPUT_DIR / "t7_three_model_predictions.csv"
INITIAL_ANNOTATIONS_PATH = OUTPUT_DIR / "t7_error_annotations_initial.csv"
REVIEWED_ANNOTATIONS_PATH = OUTPUT_DIR / "t7_error_annotations_reviewed.csv"
ENVIT5_ANNOTATIONS_PATH = OUTPUT_DIR / "envit5_t7_error_annotations.csv"

ERROR_TYPES = (
    "omission",
    "addition",
    "mistranslation",
    "lexical_choice",
    "repetition",
    "word_order_grammar",
    "named_entities_numbers",
    "fluency",
)
VALID_LABELS = set(ERROR_TYPES) | {"no_clear_error"}
LENGTH_GROUPS = ("≤10", "11–20", "21–30", ">30")

REFERENCE_AUDIT_NOTES = {
    749: (
        "Reference 'không xâm hạm lẫn nhau' is inaccurate for 'non-invasive'; "
        "this reference issue is separate from the model annotations."
    ),
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV and return its columns and rows."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def parse_labels(value: str, *, test_index: str, model: str, source: str) -> set[str]:
    """Parse labels and reject unknown or conflicting categories."""
    labels = {label.strip() for label in (value or "").split(";") if label.strip()}
    unknown = labels - VALID_LABELS
    if unknown:
        raise ValueError(
            f"Unknown {source} labels for {model} at test_index={test_index}: {sorted(unknown)}"
        )
    if "no_clear_error" in labels and len(labels) > 1:
        raise ValueError(f"no_clear_error cannot be combined with error labels at {test_index}")
    return labels


def validate_alignment(
    reference_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    columns: list[str],
    candidate_name: str,
) -> None:
    """Check row count, order, unique indices, and selected column values."""
    if len(reference_rows) != 50 or len(candidate_rows) != 50:
        raise ValueError(
            f"Expected 50 rows in each table; got {len(reference_rows)} and {len(candidate_rows)} "
            f"for {candidate_name}"
        )

    reference_indices = [row["test_index"] for row in reference_rows]
    candidate_indices = [row["test_index"] for row in candidate_rows]
    if len(set(reference_indices)) != 50 or len(set(candidate_indices)) != 50:
        raise ValueError(f"Duplicate test_index in {candidate_name}")
    if reference_indices != candidate_indices:
        raise ValueError(f"test_index sequence differs in {candidate_name}")

    for reference, candidate in zip(reference_rows, candidate_rows):
        for column in columns:
            if reference.get(column) != candidate.get(column):
                raise ValueError(
                    f"{candidate_name} changed {column} at test_index={reference['test_index']}"
                )


def validate_envit5_integrity(
    sample_rows: list[dict[str, str]],
    annotation_rows: list[dict[str, str]],
    source_lines: list[str],
    reference_lines: list[str],
    envit5_lines: list[str],
) -> None:
    """Bind each annotation to the exact aligned source, reference, and prediction."""
    validate_alignment(sample_rows, annotation_rows, ["test_index"], "EnViT5 annotations")
    if not (len(source_lines) == len(reference_lines) == len(envit5_lines) == 1268):
        raise ValueError("Canonical test streams must each contain 1268 lines")
    for sample, annotation in zip(sample_rows, annotation_rows):
        index = int(sample["test_index"])
        if sample["source_en"] != source_lines[index]:
            raise ValueError(f"Source alignment mismatch at test_index={index}")
        if sample["reference_vi"] != reference_lines[index]:
            raise ValueError(f"Reference alignment mismatch at test_index={index}")
        if sample["envit5_prediction"] != envit5_lines[index]:
            raise ValueError(f"EnViT5 prediction alignment mismatch at test_index={index}")
        prediction = annotation.get("envit5_prediction", "")
        if not prediction or prediction != sample["envit5_prediction"]:
            raise ValueError(f"Annotation prediction mismatch at test_index={index}")
        expected_hash = hashlib.sha256(prediction.encode("utf-8")).hexdigest()
        if annotation.get("envit5_prediction_sha256") != expected_hash:
            raise ValueError(f"Annotation prediction SHA-256 mismatch at test_index={index}")


def save_figure(path: Path) -> None:
    """Save a consistently formatted figure in the analysis directory."""
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def create_label_distribution_chart(counts: dict[str, Counter], path: Path, title: str) -> None:
    labels = list(ERROR_TYPES)
    positions = np.arange(len(labels))
    models = (("lstm", "LSTM Attention", "#4C78A8"), ("transformer", "Transformer", "#F58518"), ("envit5", "EnViT5-base", "#54A24B"))
    present = [model for model in models if model[0] in counts]
    width = 0.8 / len(present)

    figure, axis = plt.subplots(figsize=(12, 5))
    for index, (model, name, color) in enumerate(present):
        axis.bar(positions - 0.4 + width / 2 + index * width,
                 [counts[model].get(label, 0) for label in labels], width,
                 label=name, color=color)
    axis.set_xticks(positions, [label.replace("_", "\n") for label in labels])
    axis.set_ylabel("Số prediction có nhãn (n=50 mỗi mô hình)")
    axis.set_title(title)
    axis.legend()
    axis.set_ylim(bottom=0)
    save_figure(path)


def create_error_charts(statistics: dict) -> None:
    """Create final label, length, and annotation-overview figures."""
    model_counts = {model: Counter(statistics["models"][model]["counts"])
                    for model in ("lstm", "transformer", "envit5") if model in statistics["models"]}
    create_label_distribution_chart(
        model_counts,
        OUTPUT_DIR / "error_type_distribution.png",
        "Phân bố loại lỗi theo mô hình",
    )

    positions = np.arange(len(LENGTH_GROUPS))
    width = 0.36
    figure, axis = plt.subplots(figsize=(8, 5))
    model_order = tuple(model for model in ("lstm", "transformer", "envit5") if model in statistics["models"])
    palette = {"lstm": "#4C78A8", "transformer": "#F58518", "envit5": "#54A24B"}
    names = {"lstm": "LSTM Attention", "transformer": "Transformer", "envit5": "EnViT5-base"}
    for position, model in enumerate(model_order):
        values = [
            statistics["by_length"][group][model]["predictions_with_error"]
            for group in LENGTH_GROUPS
        ]
        offset = (position - (len(model_order) - 1) / 2) * width
        label = names[model]
        color = palette[model]
        axis.bar(positions + offset, values, width, label=label, color=color)
    axis.set_xticks(
        positions,
        [f"{group}\n(n={statistics['by_length'][group]['n']})" for group in LENGTH_GROUPS],
    )
    axis.set_ylabel("Prediction có ít nhất một nhãn lỗi")
    axis.set_title("Phân bố lỗi theo độ dài câu")
    axis.legend()
    axis.set_ylim(bottom=0)
    save_figure(OUTPUT_DIR / "error_distribution_by_length.png")

    matrix = np.array(
        [
            [
                statistics["by_length"][group][model]["counts"].get(error_type, 0)
                for error_type in ERROR_TYPES
            ]
            for model in model_order
            for group in LENGTH_GROUPS
        ]
    )
    figure, axis = plt.subplots(figsize=(12, 5))
    image = axis.imshow(matrix, cmap="YlOrRd", aspect="auto")
    axis.set_xticks(
        np.arange(len(ERROR_TYPES)),
        [error_type.replace("_", "\n") for error_type in ERROR_TYPES],
    )
    axis.set_yticks(
        np.arange(len(model_order) * len(LENGTH_GROUPS)),
        [f"{names[model]} · {group}" for model in model_order for group in LENGTH_GROUPS],
    )
    axis.set_title("Số nhãn lỗi theo nhóm độ dài")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(int(matrix[row_index, column_index])),
                ha="center",
                va="center",
                fontsize=8,
            )
    figure.colorbar(image, ax=axis, label="Số nhãn")
    save_figure(OUTPUT_DIR / "error_type_by_length.png")

    figure, axis = plt.subplots(figsize=(7, 4.5))
    model_names = [names[model] for model in model_order]
    no_clear_counts = [statistics["models"][model]["no_clear_error"] for model in model_order]
    error_counts = [statistics["models"][model]["predictions_with_any_error"] for model in model_order]
    positions = np.arange(len(model_names))
    axis.bar(
        positions - width / 2,
        no_clear_counts,
        width,
        label="Chưa thấy lỗi rõ",
        color="#72B7B2",
    )
    axis.bar(
        positions + width / 2,
        error_counts,
        width,
        label="Có ít nhất một lỗi",
        color="#E45756",
    )
    axis.set_xticks(positions, model_names)
    axis.set_ylabel("Số prediction (n=50)")
    axis.set_title("Tổng quan kết quả phân loại bản dịch")
    axis.legend(loc="upper right")
    axis.set_ylim(0, 50)
    save_figure(OUTPUT_DIR / "translation_quality_overview.png")


def build_statistics(
    initial_rows: list[dict[str, str]], reviewed_rows: list[dict[str, str]]
) -> dict:
    counts = {model: Counter() for model in ("lstm", "transformer")}
    length_counts = {
        group: {
            "n": 0,
            "lstm": {"counts": Counter(), "predictions_with_error": 0},
            "transformer": {"counts": Counter(), "predictions_with_error": 0},
        }
        for group in LENGTH_GROUPS
    }
    shared_labels = Counter()
    changed_predictions = []
    added_labels = Counter()
    removed_labels = Counter()
    changes_by_model = Counter()
    initial_by_index = {row["test_index"]: row for row in initial_rows}
    context_indices = []

    for row in reviewed_rows:
        test_index = int(row["test_index"])
        length_group = row["length_group"]
        if length_group not in LENGTH_GROUPS:
            raise ValueError(f"Unknown length group at test_index={test_index}: {length_group}")
        length_counts[length_group]["n"] += 1
        model_labels = {}

        for model in ("lstm", "transformer"):
            reviewed_column = f"{model}_reviewed_error_types"
            evidence_column = f"{model}_reviewed_evidence"
            labels = parse_labels(
                row.get(reviewed_column, ""),
                test_index=str(test_index),
                model=model,
                source="reviewed",
            )
            if not labels:
                raise ValueError(
                    f"Missing reviewed labels at test_index={test_index}, model={model}"
                )
            if not row.get(evidence_column, "").strip():
                raise ValueError(
                    f"Missing annotation evidence at test_index={test_index}, model={model}"
                )

            counts[model].update(labels)
            length_counts[length_group][model]["counts"].update(labels)
            if labels != {"no_clear_error"}:
                length_counts[length_group][model]["predictions_with_error"] += 1
            model_labels[model] = labels

            initial_labels = parse_labels(
                initial_by_index[row["test_index"]].get(f"{model}_initial_error_types", ""),
                test_index=str(test_index),
                model=model,
                source="initial",
            )
            initial_row = initial_by_index[row["test_index"]]
            if not initial_row.get(f"{model}_initial_evidence", "").strip():
                raise ValueError(
                    f"Missing initial annotation evidence at test_index={test_index}, model={model}"
                )
            if initial_row.get(f"{model}_initial_confidence") not in {"low", "medium", "high"}:
                raise ValueError(
                    f"Invalid initial confidence at test_index={test_index}, model={model}"
                )
            if labels != initial_labels:
                changed_predictions.append(
                    {
                        "test_index": test_index,
                        "model": model,
                        "initial": sorted(initial_labels),
                        "reviewed": sorted(labels),
                    }
                )
                changes_by_model[model] += 1
                added_labels.update(labels - initial_labels)
                removed_labels.update(initial_labels - labels)

        shared_labels.update(
            (model_labels["lstm"] & model_labels["transformer"]) - {"no_clear_error"}
        )
        if row["needs_context_review"].strip().lower() == "yes":
            context_indices.append(test_index)
        elif row["needs_context_review"].strip().lower() != "no":
            raise ValueError(f"Invalid context status at test_index={test_index}")

    model_statistics = {}
    for model in ("lstm", "transformer"):
        model_statistics[model] = {
            "n_predictions": 50,
            "counts": dict(counts[model]),
            "percent_of_50": {label: round(count * 2, 1) for label, count in counts[model].items()},
            "predictions_with_any_error": 50 - counts[model].get("no_clear_error", 0),
            "no_clear_error": counts[model].get("no_clear_error", 0),
        }

    for group in LENGTH_GROUPS:
        for model in ("lstm", "transformer"):
            model_counts = length_counts[group][model]
            model_counts["percent_with_error"] = round(
                100 * model_counts["predictions_with_error"] / length_counts[group]["n"], 1
            )
            model_counts["counts"] = dict(model_counts["counts"])

    return {
        "annotation_status": "AI-assisted preliminary labels; not independently human-confirmed",
        "n_sentences": 50,
        "n_predictions": 100,
        "context_review_count": len(context_indices),
        "context_review_indices": context_indices,
        "initial_to_reviewed_changed_prediction_labels": len(changed_predictions),
        "initial_to_reviewed_changed_sentences": len(
            {item["test_index"] for item in changed_predictions}
        ),
        "initial_to_reviewed_changed_by_model": dict(changes_by_model),
        "initial_to_reviewed_label_additions": dict(added_labels),
        "initial_to_reviewed_label_removals": dict(removed_labels),
        "initial_to_reviewed_label_change_events": (
            sum(added_labels.values()) + sum(removed_labels.values())
        ),
        "initial_to_reviewed_changes": changed_predictions,
        "models": model_statistics,
        "by_length": length_counts,
        "shared_error_labels_by_sentence": dict(shared_labels),
    }


def write_statistics_table(statistics: dict) -> None:
    labels = (*ERROR_TYPES, "no_clear_error")
    models = (("lstm", "LSTM"), ("transformer", "Transformer"), ("envit5", "EnViT5"))
    models = tuple((key, label) for key, label in models if key in statistics["models"])
    lines = [
        "# T7 — Thống kê lỗi dịch",
        "",
        "Nhãn LSTM/Transformer là bộ reviewed provisional đã lưu; EnViT5 là đề xuất sơ bộ có hỗ trợ AI, chưa được nhóm xác nhận độc lập. Mẫu gồm 50 câu, 50 prediction mỗi mô hình; nhãn đa trị nên tổng tỷ lệ có thể vượt 100%.",
        "",
        "| Loại nhãn | " + " | ".join(f"{label} n | {label} %" for _, label in models) + " |",
        "|" + "---:|" * (1 + 2 * len(models)),
    ]
    for label in labels:
        lstm_count = statistics["models"]["lstm"]["counts"].get(label, 0)
        transformer_count = statistics["models"]["transformer"]["counts"].get(label, 0)
        values = [f"{statistics['models'][model]['counts'].get(label, 0)} | {statistics['models'][model]['counts'].get(label, 0) / 50 * 100:.1f}%" for model, _ in models]
        lines.append(f"| `{label}` | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Theo nhóm độ dài",
            "",
            "| Nhóm | Số câu | " + " | ".join(f"{label} có lỗi n (%) | {label} không lỗi rõ" for _, label in models) + " |",
            "|" + "---:|" * (2 + 2 * len(models)),
        ]
    )
    for group in LENGTH_GROUPS:
        group_stats = statistics["by_length"][group]
        values = [f"{group_stats[model]['predictions_with_error']} ({group_stats[model]['percent_with_error']:.1f}%) | {group_stats[model]['counts'].get('no_clear_error', 0)}" for model, _ in models]
        lines.append(f"| {group} | {group_stats['n']} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "### Số nhãn theo loại và nhóm độ dài",
            "",
            "| Nhóm | " + " | ".join(label for _, label in models) + " |",
            "|---|" + "---|" * len(models),
        ]
    )
    for group in LENGTH_GROUPS:
        group_stats = statistics["by_length"][group]
        label_summary = []
        for model, _ in models:
            counts = group_stats[model]["counts"]
            label_summary.append(
                ", ".join(
                    f"{label}: {counts[label]}"
                    for label in ERROR_TYPES
                    if counts.get(label, 0)
                )
                or "không có nhãn lỗi"
            )
        lines.append(f"| {group} | " + " | ".join(label_summary) + " |")

    lines.extend(
        [
            "",
            "## Thay đổi giữa hai bộ nhãn",
            "",
            f"Tập nhãn thay đổi ở "
            f"{statistics['initial_to_reviewed_changed_prediction_labels']}/100 prediction, "
            f"trên {statistics['initial_to_reviewed_changed_sentences']}/50 câu; "
            f"có {statistics['initial_to_reviewed_label_change_events']} lần thêm hoặc "
            "bỏ một nhãn.",
            "",
            f"Cần thêm ngữ cảnh ở {statistics['context_review_count']}/50 câu: "
            + ", ".join(map(str, statistics["context_review_indices"]))
            + ".",
            f"EnViT5 cần kiểm tra ngữ cảnh ở {statistics.get('envit5_context_review_count', 0)}/50 câu: "
            + ", ".join(map(str, statistics.get("envit5_context_review_indices", []))) + ".",
            "",
        ]
    )
    (OUTPUT_DIR / "t7_error_statistics.md").write_text("\n".join(lines), encoding="utf-8")


def write_outputs(
    reviewed_fields: list[str],
    reviewed_rows: list[dict[str, str]],
    statistics: dict,
) -> None:
    # Preserve the consolidated annotation table.
    # Statistics and figures are written separately.
    (OUTPUT_DIR / "t7_error_statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_statistics_table(statistics)
    create_error_charts(statistics)


def summarize_annotations() -> dict:
    sample_fields, sample_rows = read_csv(SAMPLE_PATH)
    _, three_model_rows = read_csv(THREE_MODEL_SAMPLE_PATH)
    initial_fields, initial_rows = read_csv(INITIAL_ANNOTATIONS_PATH)
    reviewed_fields, reviewed_rows = read_csv(REVIEWED_ANNOTATIONS_PATH)
    _, envit5_rows = read_csv(ENVIT5_ANNOTATIONS_PATH)
    _, merged_rows = read_csv(
        OUTPUT_DIR / "t7_error_annotations.csv"
    )
    validate_alignment(
        three_model_rows,
        merged_rows,
        ["test_index", "source_en", "reference_vi",
         "lstm_prediction", "transformer_prediction",
         "envit5_prediction"],
        "consolidated annotations",
    )
    merged_by_index = {
        row["test_index"]: row for row in merged_rows
    }
    for row in merged_rows:
        for model in ("lstm", "transformer", "envit5"):
            parse_labels(
                row[f"{model}_error_types"],
                test_index=row["test_index"],
                model=model,
                source="consolidated",
            )

    validate_alignment(sample_rows, initial_rows, sample_fields, "initial annotations")
    validate_alignment(sample_rows, reviewed_rows, sample_fields, "reviewed annotations")
    validate_alignment(sample_rows, three_model_rows, sample_fields, "three-model prediction table")
    validate_alignment(initial_rows, reviewed_rows, initial_fields, "initial/reviewed annotations")
    source_lines = (ROOT / "src/data/processed/test.en").read_text(encoding="utf-8").splitlines()
    reference_lines = (ROOT / "src/data/processed/test.vi").read_text(encoding="utf-8").splitlines()
    lstm_lines = (ROOT / "results/bleu/lstm_attention_beam5/predictions.vi").read_text(encoding="utf-8").splitlines()
    transformer_lines = (ROOT / "results/bleu/transformer3_beam5/predictions.vi").read_text(encoding="utf-8").splitlines()
    full_envit5_lines = (ROOT / "results/evaluation/envit5/eval_test/predictions.vi").read_text(encoding="utf-8").splitlines()
    validate_envit5_integrity(three_model_rows, envit5_rows, source_lines, reference_lines, full_envit5_lines)
    if not (len(lstm_lines) == len(transformer_lines) == 1268):
        raise ValueError("Canonical LSTM and Transformer predictions must each contain 1268 lines")
    for row in three_model_rows:
        index = int(row["test_index"])
        if row["lstm_prediction"] != lstm_lines[index]:
            raise ValueError(f"LSTM prediction alignment mismatch at test_index={index}")
        if row["transformer_prediction"] != transformer_lines[index]:
            raise ValueError(f"Transformer prediction alignment mismatch at test_index={index}")

    initial_by_index = {row["test_index"]: row for row in initial_rows}
    for row in reviewed_rows:
        for column in initial_fields:
            if initial_by_index[row["test_index"]].get(column) != row.get(column):
                raise ValueError(
                    f"Reviewed file changed initial annotation field {column} "
                    f"at test_index={row['test_index']}"
                )

    for row in reviewed_rows:
        if row.get("annotation_provenance") != "independent_assistant_review;not_human_verified":
            raise ValueError(f"Unexpected annotation provenance at {row['test_index']}")
        if row.get("annotation_status") != "provisional":
            raise ValueError(f"Unexpected annotation status at {row['test_index']}")

    statistics = build_statistics(initial_rows, merged_rows)
    envit5_counts = Counter()
    envit5_by_length = {group: {"counts": Counter(), "predictions_with_error": 0, "n": 0} for group in LENGTH_GROUPS}
    envit5_context = []
    sample_by_index = {row["test_index"]: row for row in three_model_rows}
    for row in envit5_rows:
        index = row["test_index"]
        if row.get("annotation_status") != "provisional" or not row.get("annotation_provenance", "").startswith("AI_assisted_provisional;not_human_verified"):
            raise ValueError(f"Unexpected EnViT5 annotation status/provenance at {index}")
        if not row.get("envit5_evidence", "").strip() or row.get("envit5_confidence") not in {"low", "medium", "high"}:
            raise ValueError(f"Missing evidence or invalid confidence at EnViT5 test_index={index}")
        labels = parse_labels(merged_by_index[index]["envit5_error_types"], test_index=index, model="envit5", source="consolidated")
        if not labels:
            raise ValueError(f"Missing EnViT5 labels at test_index={index}")
        review = row.get("envit5_needs_context_review", "")
        if review not in {"yes", "no"}:
            raise ValueError(f"Invalid EnViT5 context review status at {index}")
        if review == "yes":
            if not row.get("envit5_review_reason", "").strip():
                raise ValueError(f"Missing context review reason at {index}")
            envit5_context.append(int(index))
        group = sample_by_index[index]["length_group"]
        envit5_counts.update(labels)
        envit5_by_length[group]["n"] += 1
        envit5_by_length[group]["counts"].update(labels)
        if labels != {"no_clear_error"}:
            envit5_by_length[group]["predictions_with_error"] += 1
    statistics["models"]["envit5"] = {
        "n_predictions": len(envit5_rows), "counts": dict(envit5_counts),
        "percent_of_50": {label: round(count * 2, 1) for label, count in envit5_counts.items()},
        "predictions_with_any_error": 50 - envit5_counts.get("no_clear_error", 0),
        "no_clear_error": envit5_counts.get("no_clear_error", 0),
        "annotation_status": "AI-assisted preliminary labels; not independently human-confirmed",
        "context_review_count": len(envit5_context), "context_review_indices": envit5_context,
    }
    for group in LENGTH_GROUPS:
        stats = envit5_by_length[group]
        stats["percent_with_error"] = round(100 * stats["predictions_with_error"] / stats["n"], 1) if stats["n"] else 0.0
        stats["counts"] = dict(stats["counts"])
        statistics["by_length"][group]["envit5"] = stats
    statistics["n_predictions"] = 150
    statistics["envit5_context_review_count"] = len(envit5_context)
    statistics["envit5_context_review_indices"] = envit5_context
    write_outputs(reviewed_fields, reviewed_rows, statistics)
    create_initial_distribution_chart(initial_rows)
    return statistics


def create_initial_distribution_chart(rows: list[dict[str, str]]) -> None:
    counts = {model: Counter() for model in ("lstm", "transformer")}
    for row in rows:
        for model in counts:
            labels = parse_labels(
                row[f"{model}_initial_error_types"],
                test_index=row["test_index"],
                model=model,
                source="initial",
            )
            counts[model].update(labels)
    create_label_distribution_chart(
        counts,
        OUTPUT_DIR / "error_type_distribution_initial.png",
        "Phân bố nhãn trong bộ chú giải ban đầu",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    statistics = summarize_annotations()
    print(
        f"PASS: {statistics['n_sentences']} câu / {statistics['n_predictions']} bản dịch; "
        f"nhãn thay đổi={statistics['initial_to_reviewed_changed_prediction_labels']} "
        f"trên {statistics['initial_to_reviewed_changed_sentences']} câu"
    )
    for model, model_stats in statistics["models"].items():
        print(
            f"{model}: {model_stats['counts']}; "
            f"no_clear_error={model_stats['no_clear_error']}"
        )
    print(f"Cần thêm ngữ cảnh: {statistics['context_review_count']} câu")


if __name__ == "__main__":
    main()
