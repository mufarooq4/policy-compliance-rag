"""Phase 1 - Transformer building blocks written from scratch.

Shape legend: B = batch, T = sequence length, D = d_model, H = n_heads, Dk = D // H.
References (cited per handout): Vaswani et al. 2017; Harvard NLP "The Annotated Transformer";
Karpathy's minGPT. No nn.Transformer / nn.MultiheadAttention is used anywhere.
"""
import math

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- masks
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """(B, T) token ids -> (B, 1, 1, T) bool. True = real token (may be attended to)."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(T: int, device=None) -> torch.Tensor:
    """(1, 1, T, T) lower-triangular bool. Position i may only attend to positions <= i."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device)).view(1, 1, T, T)


# --------------------------------------------------------------------------- embeddings
class TokenEmbedding(nn.Module):
    """Lookup table; scaled by sqrt(D) as in the original paper so it is on the same scale as the PE."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # std = D^-0.5 so that (embedding * sqrt(D)) has unit scale and tied output logits start near O(1)
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.d_model = d_model

    def forward(self, ids):                      # (B, T) -> (B, T, D)
        return self.emb(ids) * math.sqrt(self.d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)), PE(pos, 2i+1) = cos(...). Fixed, not learned."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()                       # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))                            # (1, max_len, D)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                        # (B, T, D) -> (B, T, D)
        return self.drop(x + self.pe[:, : x.size(1)])


# --------------------------------------------------------------------------- attention
class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention: softmax(QK^T / sqrt(Dk) + mask) V."""

    trace_shapes = False                         # set True to print tensor shapes once (viva demo)

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None                    # (B, H, Tq, Tk) kept for visualisation

    def forward(self, q_in, kv_in, mask=None):
        B, Tq, D = q_in.shape
        Tk = kv_in.size(1)
        # 1) project and split into heads: (B, T, D) -> (B, H, T, Dk)
        Q = self.W_q(q_in).view(B, Tq, self.h, self.d_k).transpose(1, 2)
        K = self.W_k(kv_in).view(B, Tk, self.h, self.d_k).transpose(1, 2)
        V = self.W_v(kv_in).view(B, Tk, self.h, self.d_k).transpose(1, 2)
        # 2) similarity scores: (B, H, Tq, Dk) @ (B, H, Dk, Tk) -> (B, H, Tq, Tk)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        # 3) masking: blocked positions get the most negative number -> ~0 after softmax
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        self.last_attn = attn.detach()
        # 4) weighted sum of values: (B, H, Tq, Tk) @ (B, H, Tk, Dk) -> (B, H, Tq, Dk)
        out = self.drop(attn) @ V
        # 5) merge heads: (B, H, Tq, Dk) -> (B, Tq, H*Dk = D) and final projection
        out = out.transpose(1, 2).contiguous().view(B, Tq, D)
        if MultiHeadAttention.trace_shapes:
            print(f"  MHA  Q{tuple(Q.shape)} K{tuple(K.shape)} V{tuple(V.shape)} "
                  f"scores{tuple(scores.shape)} out{tuple(out.shape)}")
        return self.W_o(out)


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D -> d_ff) -> GELU -> Linear(d_ff -> D)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- blocks (pre-LayerNorm residual)
class EncoderBlock(nn.Module):
    """x -> x + SelfAttn(LN(x)) -> x + FFN(LN(x)). Used by the encoder AND (with a causal mask) by GPT."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))     # residual connection 1
        x = x + self.drop(self.ffn(self.ln2(x)))     # residual connection 2
        return x


class DecoderBlock(nn.Module):
    """Enc-Dec decoder block: masked self-attention -> cross-attention over encoder memory -> FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, tgt_mask))               # causal + padding mask
        y = y + self.drop(self.cross_attn(self.ln2(y), memory, src_mask))  # queries=decoder, keys/values=encoder
        y = y + self.drop(self.ffn(self.ln3(y)))
        return y
