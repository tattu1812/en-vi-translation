#lỗi
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Add the project root to Python's import path
PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import your Transformer implementation
from src.models.transformer import Transformer

torch.manual_seed(0)
V, PAD, BOS, EOS = 8000, 0, 2, 3          
rand = lambda *s: torch.randint(3, V, s)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Output shape (batch has padding on both sides)
model = Transformer(V, pad_idx=PAD).to(dev).eval()
src, tgt = rand(4, 11), rand(4, 9)
src[1, 7:], src[3, 5:], tgt[2, 6:] = PAD, PAD, PAD
with torch.no_grad():
    logits, cross = model(src.to(dev), tgt.to(dev), return_attn=True)
assert logits.shape == (4, 9, V), logits.shape
assert cross.shape == (4, 4, 9, 11), cross.shape                      # (B, heads, Tt, Ts)
assert torch.allclose(cross.sum(-1), torch.ones_like(cross.sum(-1)), atol=1e-5)
assert cross[1, :, :, 7:].abs().max() == 0                            # no attention onto padded source tokens
print("1) shapes OK:", tuple(logits.shape), "cross-attn", tuple(cross.shape))

# 2) Causal mask: changing future tokens must not change current/past outputs
t = 4
tgt2 = tgt.clone()
tgt2[:, t + 1:] = rand(4, tgt.size(1) - t - 1)
tgt3 = tgt.clone()
tgt3[:, t] = rand(4)
with torch.no_grad():
    f = lambda y: model(src.to(dev), y.to(dev))
    a, b, c = f(tgt), f(tgt2), f(tgt3)
assert torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5), "future tokens leaked into the past!"
assert not torch.allclose(a[:, t + 1:], b[:, t + 1:], atol=1e-5)      # sanity: future outputs do change
assert not torch.allclose(a[:, t], c[:, t], atol=1e-5)                # sanity: current token matters
print("2) causal mask OK (max diff on past/current positions: %.2e)" % (a[:, : t + 1] - b[:, : t + 1]).abs().max())

# 3) Overfit one tiny batch (dropout off, no label smoothing)
model = Transformer(V, dropout=0.0, pad_idx=PAD).to(dev)
src = torch.cat([rand(8, 12)], 0).to(dev)
tgt = torch.cat([torch.full((8, 1), BOS), rand(8, 10), torch.full((8, 1), EOS)], 1).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.98))
for step in range(1, 301):
    loss = F.cross_entropy(model(src, tgt[:, :-1]).reshape(-1, V), tgt[:, 1:].reshape(-1), ignore_index=PAD)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f"   step {step:3d}  loss {loss.item():.4f}")
model.eval()
with torch.no_grad():
    acc = (model(src, tgt[:, :-1]).argmax(-1) == tgt[:, 1:]).float().mean().item()
assert loss.item() < 0.05 and acc == 1.0, (loss.item(), acc)
print(f"3) overfit OK: loss {loss.item():.4f}, token accuracy {acc:.0%}")

# 4) Parameter count (shared embedding is counted once)
count = lambda m: sum(p.numel() for p in m.parameters())
total = count(model)
print(f"4) params: total {total/1e6:.2f}M | embedding {count(model.emb)/1e6:.2f}M | "
      f"encoder {count(model.enc)/1e6:.2f}M | decoder {count(model.dec)/1e6:.2f}M")
if abs(total - 20e6) / 20e6 > 0.10:
    print("   WARNING: more than 10% away from the ~20M in Table 1, update the config table.")
else:
    print("   within 10% of the ~20M target in Table 1.")