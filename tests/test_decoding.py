#to run: python -m tests.test_decoding

import torch
from src.models.transformer import Transformer
from src.decoding.beam_search import beam_search
from src.decoding.greedy import greedy_decode

PAD, UNK, BOS, EOS, V = 0, 1, 2, 3, 8000
torch.manual_seed(0)
model = Transformer(V, pad_idx=PAD).eval()
KW = dict(pad_id=PAD, bos_id=BOS, eos_id=EOS, max_length=12)


def batch(seqs):
    L = max(map(len, seqs))
    ids = torch.tensor([s + [PAD] * (L - len(s)) for s in seqs])
    return ids, torch.tensor([len(s) for s in seqs]), ids.eq(PAD)


seqs = [torch.randint(4, V, (n,)).tolist() for n in (9, 5, 7)]
src, lens, mask = batch(seqs)

# 1) incremental decode_step == teacher-forced forward
tgt = torch.randint(4, V, (3, 8))
tgt[:, 0] = BOS
with torch.no_grad():
    full = model(src, tgt)
    st = model.init_decoder_state(model.encode(src, lens, mask))
    for t in range(tgt.size(1)):
        step, st, attn = model.decode_step(tgt[:, t], st)
        assert torch.allclose(step, full[:, t], atol=1e-4), t
    assert attn.shape == (3, 4, src.size(1)) and attn[1, :, 5:].abs().max() == 0
print("1) decode_step matches forward; attn", tuple(attn.shape))

# 2) beam_size=1 == greedy ; beam search runs and gives valid output
g = greedy_decode(model, src, lens, mask, **KW)
b1 = beam_search(model, src, lens, mask, beam_size=1, **KW)
assert torch.equal(g.token_ids, b1.token_ids) and torch.equal(g.log_scores, b1.log_scores)
b4 = beam_search(model, src, lens, mask, beam_size=4, **KW)
assert b4.token_ids.shape[0] == 3 and (b4.lengths <= 12).all()
print("2) beam=1 == greedy; beam=4 lengths", b4.lengths.tolist(), "finished", b4.finished.tolist())

# 3) padded batch == each sentence decoded alone
for i, s in enumerate(seqs):
    one = beam_search(model, *batch([s]), beam_size=4, **KW)
    n = int(b4.lengths[i])
    assert one.token_ids[0].tolist() == b4.token_ids[i, :n].tolist() and abs(float(one.log_scores[0] - b4.log_scores[i])) < 1e-4
print("3) padded batch == single-sentence decoding")

# 4) the old training path still works (return_attn)
lg, cr = model(src, tgt, return_attn=True)
assert lg.shape == (3, 8, V) and cr.shape == (3, 4, 8, src.size(1))
print("4) forward(return_attn) OK")