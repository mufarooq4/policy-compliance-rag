"""Phase 1 - the three minimal Transformer variants (BERT-style, GPT-style, T5/BART-style)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (DecoderBlock, EncoderBlock, SinusoidalPositionalEncoding, TokenEmbedding,
                     make_causal_mask, make_padding_mask)


class EncoderClassifier(nn.Module):
    """Encoder-only (BERT-style). Input starts with <cls>; its final hidden state feeds a linear classifier."""

    def __init__(self, vocab_size, n_classes, pad_id, d_model=128, n_heads=4, n_layers=2, d_ff=512,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, ids):                                  # ids: (B, T)
        mask = make_padding_mask(ids, self.pad_id)           # (B, 1, 1, T) - no causal mask: bidirectional
        x = self.pos(self.embed(ids))                        # (B, T, D)
        for blk in self.blocks:
            x = blk(x, mask)
        cls = self.ln_f(x)[:, 0]                             # (B, D) hidden state of <cls>
        return self.head(cls)                                # (B, n_classes)


class DecoderLM(nn.Module):
    """Decoder-only (GPT-style) causal language model with tied input/output embeddings."""

    def __init__(self, vocab_size, pad_id, d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=128,
                 dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight          # weight tying

    def forward(self, ids):                                  # (B, T) -> logits (B, T, V)
        T = ids.size(1)
        mask = make_causal_mask(T, ids.device) & make_padding_mask(ids, self.pad_id)   # (B, 1, T, T)
        x = self.pos(self.embed(ids))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=30, temperature=0.8, top_k=20, eos_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.max_len:]
            logits = self(ctx)[:, -1] / max(temperature, 1e-5)          # (B, V) next-token logits
            if top_k:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids


class Seq2SeqTransformer(nn.Module):
    """Encoder-Decoder (T5/BART-style) for clause -> plain-English simplification."""

    def __init__(self, vocab_size, pad_id, d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=128,
                 dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)     # shared src/tgt vocab
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.enc_blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.dec_blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln_enc, self.ln_dec = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight

    def encode(self, src):                                   # (B, S) -> memory (B, S, D), src_mask (B,1,1,S)
        src_mask = make_padding_mask(src, self.pad_id)
        x = self.pos(self.embed(src))
        for blk in self.enc_blocks:
            x = blk(x, src_mask)
        return self.ln_enc(x), src_mask

    def decode(self, tgt_in, memory, src_mask):              # (B, T) -> logits (B, T, V)
        T = tgt_in.size(1)
        tgt_mask = make_causal_mask(T, tgt_in.device) & make_padding_mask(tgt_in, self.pad_id)
        y = self.pos(self.embed(tgt_in))
        for blk in self.dec_blocks:
            y = blk(y, memory, tgt_mask, src_mask)
        return self.lm_head(self.ln_dec(y))

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=48, no_repeat_ngram=2):
        """Greedy decoding with a no-repeat-bigram block: a tiny model trained on ~900 pairs otherwise
        loops ("order order order"), the classic degeneration of greedy search."""
        self.eval()
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode(ys, memory, src_mask)[:, -1]
            if no_repeat_ngram and ys.size(1) >= no_repeat_ngram:
                for b in range(ys.size(0)):
                    seq = ys[b].tolist()
                    prefix = tuple(seq[-(no_repeat_ngram - 1):])
                    banned = {seq[i + no_repeat_ngram - 1] for i in range(len(seq) - no_repeat_ngram + 1)
                              if tuple(seq[i:i + no_repeat_ngram - 1]) == prefix}
                    if banned:
                        logits[b, list(banned)] = float("-inf")
            nxt = logits.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
            done |= nxt.squeeze(1) == eos_id
            if done.all():
                break
        return ys


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
