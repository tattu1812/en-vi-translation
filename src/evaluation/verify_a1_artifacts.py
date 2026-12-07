"""Recompute A1 corpus BLEU from prediction files, without model inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU

NAMES = ('lstm_greedy', 'lstm_beam5', 'transformer_greedy', 'transformer_beam5')
GROUPS = {'le_10': (1, 10), '11_20': (11, 20), '21_30': (21, 30), 'gt_30': (31, float('inf'))}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(metric, predictions, references):
    value = metric.corpus_score(predictions, [references])
    return {'bleu': value.score, 'signature': str(metric.get_signature()),
            'hypothesis_length': value.sys_len, 'reference_length': value.ref_len,
            'brevity_penalty': value.bp, 'precisions': value.precisions}


def paired_bootstrap(metric, greedy, beam, references, *, seed=42, samples=1000):
    if samples < 1:
        raise ValueError('samples must be positive')
    a = np.asarray(metric._extract_corpus_statistics(greedy, [references]), dtype=np.int64)
    b = np.asarray(metric._extract_corpus_statistics(beam, [references]), dtype=np.int64)
    rng = np.random.default_rng(seed)
    differences = []
    def calc(v):
        return BLEU.compute_bleu(v[2:6].tolist(), v[6:10].tolist(), int(v[0]), int(v[1]),
                                 smooth_method='exp', effective_order=False).score
    for _ in range(samples):
        idx = rng.integers(0, len(references), len(references))
        differences.append(calc(b[idx].sum(axis=0)) - calc(a[idx].sum(axis=0)))
    return {'method': 'paired bootstrap percentile CI on corpus BLEU', 'seed': seed,
            'resamples': samples, 'ci_95_percentile': np.percentile(differences, [2.5, 97.5]).tolist(),
            'fraction_delta_le_zero': float(np.mean(np.asarray(differences) <= 0)),
            'note': 'Tail proportion is not a null-hypothesis p-value.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path, help='extracted full/ directory')
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if sacrebleu.__version__ != '2.6.0':
        raise ValueError('sacrebleu==2.6.0 is required')
    manifest = json.loads((args.results / 'manifest.json').read_text(encoding='utf8'))
    for path, key in [(args.source, 'processed/test.en'), (args.reference, 'processed/test.vi'),
                      (args.tokenizer, 'tokenizer/spm_envi_bpe_8000.model')]:
        if digest(path) != manifest['dataset'][key]['expected_sha256']:
            raise ValueError(f'raw SHA mismatch: {path}; use the byte-identical LF dataset')
    sources = args.source.read_text(encoding='utf8').splitlines()
    references = args.reference.read_text(encoding='utf8').splitlines()
    if len(sources) != len(references) or len(sources) != manifest['sentences']:
        raise ValueError('source/reference count mismatch')
    metric = BLEU(tokenize='13a', lowercase=False, smooth_method='exp', effective_order=False)
    rows, predictions = [], {}
    for name in NAMES:
        pred = (args.results/name/'predictions.vi').read_text(encoding='utf8').splitlines()
        if len(pred) != len(sources): raise ValueError(f'prediction count mismatch: {name}')
        predictions[name] = pred
        recorded = json.loads((args.results/name/'evaluation.json').read_text(encoding='utf8'))
        sets = [('overall', list(range(len(sources))))] + [
            (group, [i for i, text in enumerate(sources) if low <= len(text.split()) <= high])
            for group, (low, high) in GROUPS.items()]
        for group, indices in sets:
            if not indices: raise ValueError(f'empty length group: {group}')
            actual = score(metric, [pred[i] for i in indices], [references[i] for i in indices])
            prior = recorded['overall'] if group == 'overall' else recorded['by_length'][group]
            diff = abs(prior['bleu'] - round(actual['bleu'], 4))
            ok = diff <= 0.0001 and prior['num_sentences'] == len(indices) and prior['signature'] == actual['signature']
            rows.append({'experiment': name, 'group': group, 'kaggle_bleu': prior['bleu'],
                         'recomputed_bleu': round(actual['bleu'], 4), 'absolute_difference': diff,
                         'count': len(indices), 'signature': actual['signature'], 'status': 'PASS' if ok else 'FAIL',
                         'details': actual})
    intervals = {m: paired_bootstrap(metric, predictions[m+'_greedy'], predictions[m+'_beam5'], references,
                                      seed=args.seed, samples=args.bootstrap_samples) for m in ('lstm', 'transformer')}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'independent_bleu.json').write_text(json.dumps({'rows': rows, 'bootstrap': intervals},
                                               ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    with (args.output/'independent_bleu.csv').open('w', encoding='utf8', newline='') as f:
        fields = [k for k in rows[0] if k != 'details']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    if any(row['status'] != 'PASS' for row in rows):
        raise SystemExit('BLEU verification FAILED; inspect CSV/JSON')
    print(f"BLEU verification PASS: {len(rows)} rows; bootstrap {args.bootstrap_samples}, seed {args.seed}")


if __name__ == '__main__':
    main()
