import numpy as np
import pytest
import sentencepiece as spm
import torch

from src.data.dataloader import TOKENIZER_PATH
from src.decoding.beam_search import beam_search
from src.evaluation.attention_data import aggregate_attention, labels
from src.evaluation.visualize_attention import fig_heat, replay
from tests.test_shared_decoding import MockTransformer


class Pieces:
    pieces = ['<pad>', '<unk>', '<s>', '</s>', '▁Xin', '▁Vi', 'ệt', ',', '▁English', 'ly']

    def id_to_piece(self, token): return self.pieces[token]
    def is_unknown(self, token): return token == 1
    def is_control(self, token): return token in (2, 3)
    def decode_ids(self, ids): return ''.join(self.pieces[i] for i in ids).replace('▁', '')


def test_source_sum_target_mean_preserves_row_mass_and_specials():
    source = [8, 9, 3, 0]
    target = [4, 5, 6, 7, 3, 0]
    matrix = np.arange(24, dtype=float).reshape(6, 4) / 100
    result = aggregate_attention(matrix, Pieces(), source, target)
    assert labels(result.source_groups) == ['Englishly', '</s>']
    assert labels(result.target_groups) == ['Xin', 'Việt,', '</s>']
    assert result.weights.shape == (3, 2)
    assert result.weights[1, 0] == pytest.approx(matrix[1:4, :2].mean(axis=0).sum())
    assert result.weights.sum(axis=1) == pytest.approx([matrix[:1, :-1].sum(), matrix[1:4, :-1].mean(axis=0).sum(), matrix[4:5, :-1].sum()])
    assert result.excluded_padding_mass == pytest.approx(matrix.sum() - matrix[:-1, :-1].sum())
    heads = aggregate_attention(np.stack([matrix, matrix * 2]), Pieces(), source, target)
    np.testing.assert_allclose(heads.weights[1], result.weights * 2)


def test_actual_tokenizer_unicode_and_punctuation():
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    source = sp.encode('The translation is ready.', out_type=int) + [3]
    target = sp.encode('Xin chào, Việt Nam!', out_type=int) + [3]
    a = np.full((len(target), len(source)), 1 / len(source))
    result = aggregate_attention(a, sp, source, target)
    assert result.weights.shape == (len(result.target_groups), len(result.source_groups))
    assert ' '.join(labels(result.target_groups)[:-1]) == 'Xin chào, Việt Nam!'
    assert labels(result.target_groups)[-1] == '</s>'
    token_row_mass = a.sum(axis=1)
    expected = [token_row_mass[group['indices']].mean() for group in result.target_groups]
    assert result.weights.sum(axis=1) == pytest.approx(expected)


@pytest.mark.parametrize('kind', ['lstm', 'transformer'])
def test_replay_follows_selected_beam5_including_eos(kind):
    model = MockTransformer()
    source = (torch.tensor([[7, 3]]), torch.tensor([2]), torch.tensor([[False, False]]))
    hyp = beam_search(model, *source, beam_size=5, max_length=3)
    ids = hyp.token_ids[0, :hyp.lengths[0]].tolist()
    assert ids == [4, 3]

    class ReplayModel:
        def __call__(self, *args, **kwargs):
            decoder = args[3] if kind == 'lstm' else args[1]
            assert decoder.tolist() == [[2] + ids[:-1]]
            rows = torch.tensor([[[0.8, 0.2], [0.1, 0.9]]])
            return None, rows if kind == 'lstm' else rows[:, None]

    attention = replay(ReplayModel(), source, ids, kind)
    assert attention.shape[-2] == len(ids)
    assert attention[..., -1, 1].item() == pytest.approx(0.9)


@pytest.mark.parametrize('count', [5, 15, 40])
def test_export_with_short_medium_long_word_labels(tmp_path, count):
    source = [8, 9] * count + [3]
    target = [5, 6, 7] * count + [3]
    matrix = np.full((len(target), len(source)), 1 / len(source))
    grouped = aggregate_attention(matrix, Pieces(), source, target)
    path = tmp_path / str(count)
    fig_heat(grouped.weights, labels(grouped.source_groups), labels(grouped.target_groups), 'Tiếng Việt', path, max(1, grouped.weights.max()))
    assert path.with_suffix('.png').stat().st_size > 0
    assert path.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
