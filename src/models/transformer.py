import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017), added to the (already scaled) embeddings."""
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):                       # x: (B, T, d)
        return x + self.pe[: x.size(1)]


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """q: (B,H,Tq,dk), k/v: (B,H,Tk,dk), mask: bool broadcastable to (B,H,Tq,Tk), True = may attend."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = scores.softmax(dim=-1)
    out = (dropout(attn) if dropout is not None else attn) @ v
    return out, attn                            # attn is returned before dropout


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, mask):            # queries from x, keys/values from mem
        B = x.size(0)
        split = lambda t: t.view(B, -1, self.h, self.dk).transpose(1, 2)
        q, k, v = split(self.wq(x)), split(self.wk(mem)), split(self.wv(mem))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.drop)
        return self.wo(out.transpose(1, 2).reshape(B, -1, self.h * self.dk)), attn   # attn: (B,H,Tq,Tk)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn, self.ff = MultiHeadAttention(d_model, n_heads, dropout), FeedForward(d_model, d_ff)
        self.n1, self.n2, self.drop = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.n1(x + self.drop(self.attn(x, x, src_mask)[0]))      # residual + post-LN
        return self.n2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff)
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.n1(x + self.drop(self.self_attn(x, x, tgt_mask)[0]))
        c, cross = self.cross_attn(x, memory, src_mask)
        x = self.n2(x + self.drop(c))
        return self.n3(x + self.drop(self.ff(x))), cross              # cross: (B,H,Tt,Ts)


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=4, d_ff=1024, n_layers=3,
                 dropout=0.3, pad_idx=0, max_len=512):
        super().__init__()
        self.d_model, self.pad_idx = d_model, pad_idx
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)   # shared: encoder, decoder, output layer
        self.pos, self.drop = PositionalEncoding(d_model, max_len), nn.Dropout(dropout)
        self.enc = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.dec = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.emb.weight, 0.0, d_model ** -0.5)             # so emb * sqrt(d) has unit variance
        with torch.no_grad():
            self.emb.weight[pad_idx].zero_()

    def embed(self, tokens):
        return self.drop(self.pos(self.emb(tokens) * math.sqrt(self.d_model)))

    def _encode(self, src, src_mask=None):                                  # src: (B, Ts)
        if src_mask is None:
            src_mask = (src != self.pad_idx)[:, None, None, :]              # (B,1,1,Ts), True = real token
        x = self.embed(src)
        for layer in self.enc:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt, memory, src_mask):                                # tgt: (B, Tt)
        T = tgt.size(1)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))
        tgt_mask = (tgt != self.pad_idx)[:, None, None, :] & causal         # (B,1,Tt,Tt)
        x = self.embed(tgt)
        for layer in self.dec:
            x, cross = layer(x, memory, src_mask, tgt_mask)
        return x @ self.emb.weight.T, cross                                 # logits (B,Tt,V), last-layer cross-attn

    def forward(self, src, tgt, return_attn=False):
        memory, src_mask = self._encode(src)
        logits, cross = self.decode(tgt, memory, src_mask)
        return (logits, cross) if return_attn else logits

    # ---- decoding interface for beam_search / greedy_decode (Trung's DecodingModel protocol) ----
    def encode(self, src_ids, src_lengths, src_padding_mask):
        """src_padding_mask: bool (B,S), True = PAD (opposite of the internal mask convention)."""
        memory, src_mask = self._encode(src_ids, ~src_padding_mask[:, None, None, :])
        return {"memory": memory, "src_mask": src_mask}

    def init_decoder_state(self, encoded):
        B = encoded["memory"].size(0)
        prefix = torch.empty(B, 0, dtype=torch.long, device=encoded["memory"].device)   # tokens fed so far (starts with BOS at the first step)
        return {**encoded, "prefix": prefix}

    def decode_step(self, last_token, state):
        """last_token: (N,). Re-runs the decoder over the whole prefix (no KV cache), returns the last position."""
        prefix = torch.cat([state["prefix"], last_token[:, None]], dim=1)
        logits, cross = self.decode(prefix, state["memory"], state["src_mask"])
        return logits[:, -1], {**state, "prefix": prefix}, cross[:, :, -1]               # logits (N,V), attn (N,H,Ts)

    def reorder_state(self, state, indices):
        return {k: v.index_select(0, indices) for k, v in state.items()}