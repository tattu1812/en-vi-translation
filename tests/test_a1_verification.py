from sacrebleu.metrics import BLEU

from src.evaluation.verify_a1_artifacts import paired_bootstrap, score


def test_perfect_score_and_paired_bootstrap_identity():
    references = ['this is a simple test', 'another sentence with four words']
    metric = BLEU(tokenize='13a', lowercase=False, smooth_method='exp', effective_order=False)
    assert abs(score(metric, references, references)['bleu'] - 100.0) < 1e-9
    result = paired_bootstrap(metric, references, references, references, seed=42, samples=20)
    assert result['ci_95_percentile'] == [0.0, 0.0]
    assert result['fraction_delta_le_zero'] == 1.0
