import hashlib

import pytest

from src.evaluation.summarize_t7_error_analysis import validate_envit5_integrity


def _fixture():
    sources = [f"source {index}" for index in range(1268)]
    references = [f"reference {index}" for index in range(1268)]
    predictions = [f"prediction {index}" for index in range(1268)]
    indices = list(range(50))
    sample = [
        {
            "test_index": str(index),
            "source_en": sources[index],
            "reference_vi": references[index],
            "envit5_prediction": predictions[index],
        }
        for index in indices
    ]
    annotations = [
        {
            "test_index": str(index),
            "envit5_prediction": predictions[index],
            "envit5_prediction_sha256": hashlib.sha256(
                predictions[index].encode("utf-8")
            ).hexdigest(),
        }
        for index in indices
    ]
    return sample, annotations, sources, references, predictions


def test_envit5_annotation_is_bound_to_exact_prediction():
    sample, annotations, sources, references, predictions = _fixture()
    validate_envit5_integrity(sample, annotations, sources, references, predictions)


def test_prediction_change_without_annotation_update_fails():
    sample, annotations, sources, references, predictions = _fixture()
    sample[7]["envit5_prediction"] = "tampered prediction"
    predictions[7] = "tampered prediction"
    with pytest.raises(ValueError, match="Annotation prediction mismatch at test_index=7"):
        validate_envit5_integrity(sample, annotations, sources, references, predictions)
