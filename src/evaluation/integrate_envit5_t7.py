"""Join saved EnViT5 predictions to the existing, fixed T7 sample."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T7 = ROOT / "results/analysis/t7"


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def main() -> None:
    test_source = read_lines(ROOT / "src/data/processed/test.en")
    test_reference = read_lines(ROOT / "src/data/processed/test.vi")
    envit5 = read_lines(ROOT / "results/evaluation/envit5/eval_test/predictions.vi")
    if not (len(test_source) == len(test_reference) == len(envit5) == 1268):
        raise ValueError("Test source/reference/EnViT5 prediction count mismatch")
    with (T7 / "t7_translation_error_analysis.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        original_fields = list(rows[0])
    if len(rows) != 50 or len({row["test_index"] for row in rows}) != 50:
        raise ValueError("Expected the existing 50 unique T7 indices")
    for row in rows:
        index = int(row["test_index"])
        if row["source_en"] != test_source[index] or row["reference_vi"] != test_reference[index]:
            raise ValueError(f"Existing T7 row does not align with test data at {index}")
        row["envit5_prediction"] = envit5[index]
    fields = [*original_fields, "envit5_prediction"]
    out = T7 / "t7_three_model_predictions.csv"
    annotation_path = T7 / "archive/envit5_t7_error_annotations.csv"
    if annotation_path.exists():
        with annotation_path.open(encoding="utf-8-sig", newline="") as stream:
            annotations = {int(row["test_index"]): row for row in csv.DictReader(stream)}
        if len(annotations) != 50:
            raise ValueError("Expected 50 EnViT5 annotations before integration")
        for row in rows:
            index = int(row["test_index"])
            annotation = annotations[index]
            prediction = envit5[index]
            if annotation.get("envit5_prediction") != prediction:
                raise ValueError(f"Prediction changed since annotation at test_index={index}; reannotation is required")
            expected_hash = hashlib.sha256(prediction.encode("utf-8")).hexdigest()
            if annotation.get("envit5_prediction_sha256") != expected_hash:
                raise ValueError(f"Prediction hash mismatch since annotation at test_index={index}")
    if out.exists():
        with out.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
        if existing != rows:
            raise ValueError("Integrated T7 CSV already exists and differs; refusing to overwrite reviewed data")
        print(f"PASS: {len(rows)} existing rows align; left integrated predictions and annotations unchanged")
        return
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS: {len(rows)} unchanged T7 indices; source/reference verified; EnViT5 joined by test_index")


if __name__ == "__main__":
    main()
