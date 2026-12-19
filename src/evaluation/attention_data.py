"""Shared, auditable aggregation of SentencePiece attention into word groups."""
from dataclasses import dataclass

import numpy as np


@dataclass
class WordAttention:
    source_groups: list
    target_groups: list
    weights: np.ndarray
    excluded_padding_mass: float
    target_row_mass: np.ndarray


def group_pieces(tokenizer, ids, pad_id=0, bos_id=2, eos_id=3):
    """Group contiguous pieces by SentencePiece whitespace; retain EOS/UNK separately.

    PAD is excluded explicitly. BOS is a decoder input, not a predicted token;
    if present in an analysed output it is retained as a separate special group.
    Each group records original positions and IDs so the sum is traceable;
    individual values are retained separately in the token-level matrix.
    """
    ids = [int(value) for value in ids]
    groups = []
    for index, token in enumerate(ids):
        if token == pad_id:
            continue
        piece = tokenizer.id_to_piece(token)
        special = token in (bos_id, eos_id) or tokenizer.is_unknown(token) or tokenizer.is_control(token)
        boundary = piece.startswith('▁')
        if special or boundary or not groups or groups[-1]['special']:
            groups.append({'indices': [], 'ids': [], 'pieces': [], 'special': special})
        group = groups[-1]
        group['indices'].append(index)
        group['ids'].append(token)
        group['pieces'].append(piece)
    for group in groups:
        if group['special']:
            group['label'] = group['pieces'][0]
        else:
            group['label'] = tokenizer.decode_ids(group['ids']) or ''.join(group['pieces']).replace('▁', '')
    return groups


def aggregate_attention(attention, tokenizer, source_ids, target_ids, pad_id=0):
    """Sum source subwords and average target subwords, independently per head.

    For target group G and source group H, output[G,H] is the mean over target
    subwords in G of the sum over source subwords in H. Each target-word row
    therefore retains the attention mass of its constituent token rows on
    non-PAD source positions. PAD rows/columns are excluded and their original
    mass is recorded. Supports [T,S] and [heads,T,S].
    """
    matrix = np.asarray(attention)
    source_ids = [int(x) for x in source_ids]
    target_ids = [int(x) for x in target_ids]
    if matrix.ndim not in (2, 3) or matrix.shape[-2:] != (len(target_ids), len(source_ids)):
        raise ValueError('attention shape must match target and source IDs')
    if not np.isfinite(matrix).all() or (matrix < -1e-7).any():
        raise ValueError('attention must be finite and nonnegative')
    source = group_pieces(tokenizer, source_ids, pad_id=pad_id)
    target = group_pieces(tokenizer, target_ids, pad_id=pad_id)
    if not source or not target:
        raise ValueError('at least one non-padding source and target token is required')
    output = np.empty(matrix.shape[:-2] + (len(target), len(source)), dtype=np.float64)
    for t, tg in enumerate(target):
        for s, sg in enumerate(source):
            block = np.take(np.take(matrix, tg['indices'], axis=-2), sg['indices'], axis=-1)
            output[..., t, s] = block.mean(axis=-2, dtype=np.float64).sum(axis=-1, dtype=np.float64)
    kept_rows = [i for i, token in enumerate(target_ids) if token != pad_id]
    kept_cols = [i for i, token in enumerate(source_ids) if token != pad_id]
    kept = np.take(np.take(matrix, kept_rows, axis=-2), kept_cols, axis=-1)
    expected_row_mass = np.stack([
        np.take(kept, group['indices'], axis=-2).sum(axis=-1, dtype=np.float64).mean(axis=-1)
        for group in target
    ], axis=-1)
    actual_row_mass = output.sum(axis=-1, dtype=np.float64)
    if not np.allclose(actual_row_mass, expected_row_mass, atol=1e-6, rtol=1e-6):
        raise AssertionError('per-target-group source attention mass changed during aggregation')
    excluded = float(matrix.sum(dtype=np.float64) - kept.sum(dtype=np.float64))
    return WordAttention(source, target, output, excluded, actual_row_mass)


def labels(groups):
    return [group['label'] for group in groups]
