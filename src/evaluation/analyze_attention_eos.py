"""Audit source-EOS attention from saved hypothesis replay; never runs inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm


def eos_statistics(attention, source_ids, target_ids, eos_id=3, pad_id=0, bos_id=2):
    a = np.asarray(attention)
    src, tgt = np.asarray(source_ids), np.asarray(target_ids)
    if a.ndim == 3:
        a = a.mean(axis=0)
    if a.ndim != 2 or a.shape != (len(tgt), len(src)):
        raise ValueError('attention/ID shapes do not agree')
    if len(src) == 0 or list(src).count(eos_id) != 1 or src[-1] != eos_id:
        raise ValueError('expected exactly one source EOS at last valid position')
    if (src == pad_id).any() or (tgt == pad_id).any() or (src == bos_id).any() or (tgt == bos_id).any():
        raise ValueError('unexpected padding or BOS in batch-one saved hypotheses')
    if list(tgt).count(eos_id) > 1 or ((tgt == eos_id).any() and tgt[-1] != eos_id):
        raise ValueError('unexpected target EOS position')
    if not np.isfinite(a).all() or (a < -1e-7).any() or not np.allclose(a.sum(-1), 1, atol=2e-5):
        raise ValueError('invalid attention')
    values = a[:, -1].astype(np.float64)
    without = values[tgt != eos_id]
    return {
        'source_eos_id': int(eos_id), 'source_eos_index_zero_based': len(src)-1,
        'source_length_including_eos': len(src), 'target_steps': len(tgt),
        'target_eos_included': bool(tgt[-1] == eos_id), 'pad_count': 0,
        'eos_attention_each_step': values.tolist(),
        'mean_including_target_eos': float(values.mean()),
        'mean_excluding_target_eos': float(without.mean()) if len(without) else None,
        'maximum': float(values.max()), 'median': float(np.median(values)),
        'fraction_steps_eos_argmax': float(np.mean(a.argmax(-1) == len(src)-1)),
        'mean_non_eos_source_mass': float(a[:, :-1].sum(-1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attention-dir', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    if (tokenizer.pad_id(), tokenizer.bos_id(), tokenizer.eos_id()) != (0, 2, 3):
        raise ValueError('tokenizer special IDs differ from expected V3 contract')
    results = []
    for name in ('short', 'medium', 'long'):
        for model in ('lstm', 'transformer'):
            base = args.attention_dir / model / name
            meta = json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
            with np.load(base.with_suffix('.npz')) as d:
                src, tgt, a = d['source_ids'], d['target_ids'], d['attention']
                if src.tolist() != meta['source_ids'] or tgt.tolist() != meta['target_ids']:
                    raise ValueError('NPZ IDs do not match metadata')
                if [tokenizer.id_to_piece(int(x)) for x in src] != meta['source_labels']:
                    raise ValueError('source labels do not match tokenizer IDs')
                if [tokenizer.id_to_piece(int(x)) for x in tgt] != meta['target_labels']:
                    raise ValueError('target labels do not match tokenizer IDs')
                if not meta['matches_a1']:
                    raise ValueError('hypothesis does not match A1 prediction')
                row = eos_statistics(a, src, tgt)
            row.update(model=model, example=name, sentence_id=meta['sentence_id_1based'])
            results.append(row)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'definition': 'column source EOS, average over generated prediction steps; no renormalization; Transformer is arithmetic head mean', 'results': results}, indent=2)+'\n', encoding='utf-8')
    print('EOS_CHECK_COMPLETE', args.output)


if __name__ == '__main__':
    main()
