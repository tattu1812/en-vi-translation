import numpy as np
import pytest
from src.evaluation.analyze_attention_eos import eos_statistics


def test_eos_stats_and_target_eos_exclusion():
    a = np.array([[0.2, 0.8], [0.7, 0.3]])
    result = eos_statistics(a, [7, 3], [8, 3])
    assert result['mean_including_target_eos'] == pytest.approx(0.55)
    assert result['mean_excluding_target_eos'] == pytest.approx(0.8)
    assert result['fraction_steps_eos_argmax'] == 0.5
    assert result['mean_non_eos_source_mass'] == pytest.approx(0.45)
    assert eos_statistics(np.stack([a, a]), [7, 3], [8, 3]) == result


@pytest.mark.parametrize('src,tgt', [([3, 7], [8, 3]), ([7, 3], [8, 0]), ([7, 3], [3, 8])])
def test_rejects_wrong_special_tokens(src, tgt):
    with pytest.raises(ValueError):
        eos_statistics(np.array([[0.2, 0.8], [0.7, 0.3]]), src, tgt)
