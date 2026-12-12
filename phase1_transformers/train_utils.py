"""Phase 1 - datasets, a generic training loop with train/val loss tracking, and mask unit tests."""
import copy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# --------------------------------------------------------------------------- datasets
class ClassificationDataset(Dataset):
    def __init__(self, texts, labels, tok, max_len=64):
        self.x = [tok.encode(t, add_cls=True, max_len=max_len) for t in texts]
        self.y = labels

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class LMDataset(Dataset):
    """Fixed-length windows over one long token stream. x = w[:-1], y = w[1:] (next-token targets)."""

    def __init__(self, stream, block=128, stride=64):
        self.blocks = [stream[i: i + block + 1] for i in range(0, max(1, len(stream) - block - 1), stride)]

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        w = self.blocks[i]
        return w[:-1], w[1:]


class Seq2SeqDataset(Dataset):
    def __init__(self, pairs, tok, src_len=128, tgt_len=48):
        self.data = [(tok.encode(s, add_eos=True, max_len=src_len),
                      tok.encode(t, add_bos=True, add_eos=True, max_len=tgt_len)) for s, t in pairs]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def pad_batch(seqs, pad_id):
    T = max(len(s) for s in seqs)
    return torch.tensor([list(s) + [pad_id] * (T - len(s)) for s in seqs], dtype=torch.long)


def make_collate(kind, pad_id):
    def collate(batch):
        if kind == "cls":
            xs, ys = zip(*batch)
            return pad_batch(xs, pad_id), torch.tensor(ys)
        if kind == "lm":
            xs, ys = zip(*batch)
            return pad_batch(xs, pad_id), pad_batch(ys, pad_id)
        src, tgt = zip(*batch)
        tgt = pad_batch(tgt, pad_id)
        return pad_batch(src, pad_id), tgt[:, :-1], tgt[:, 1:]       # src, decoder input, decoder target
    return collate


# --------------------------------------------------------------------------- loss per variant
def loss_cls(model, batch, device):
    x, y = (t.to(device) for t in batch)
    return F.cross_entropy(model(x), y)


def loss_lm(model, batch, device, pad_id):
    x, y = (t.to(device) for t in batch)
    logits = model(x)                                                   # (B, T, V)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=pad_id)


def loss_s2s(model, batch, device, pad_id):
    src, tgt_in, tgt_out = (t.to(device) for t in batch)
    logits = model(src, tgt_in)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=pad_id,
                           label_smoothing=0.05)


# --------------------------------------------------------------------------- training loop
def train_model(model, train_dl, val_dl, loss_fn, device, epochs=20, lr=3e-4, weight_decay=0.01,
                warmup_frac=0.05, patience=6, name="model"):
    """AdamW + linear warmup + cosine decay, grad clipping, keeps the best-validation weights."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * max(1, len(train_dl))
    warm = max(1, int(warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    hist = {"train": [], "val": []}
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        tl = 0.0
        for batch in train_dl:
            loss = loss_fn(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item()
        vl = evaluate_loss(model, val_dl, loss_fn, device)
        hist["train"].append(tl / max(1, len(train_dl)))
        hist["val"].append(vl)
        print(f"[{name}] epoch {ep:2d}  train {hist['train'][-1]:.4f}  val {vl:.4f}")
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] early stop (no val improvement for {patience} epochs)")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def evaluate_loss(model, dl, loss_fn, device):
    model.eval()
    tot = 0.0
    for batch in dl:
        tot += loss_fn(model, batch, device).item()
    return tot / max(1, len(dl))


# --------------------------------------------------------------------------- mask unit tests (great for the viva)
@torch.no_grad()
def test_causal_mask(model, vocab_size, device, T=16, cut=8, is_s2s=False, pad_id=0):
    """Changing tokens AFTER position `cut` must not change logits AT or BEFORE `cut` (no look-ahead)."""
    model.eval()
    lo = 5  # avoid special-token ids
    x = torch.randint(lo, vocab_size, (2, T), device=device)
    x2 = x.clone()
    x2[:, cut + 1:] = torch.randint(lo, vocab_size, (2, T - cut - 1), device=device)
    if is_s2s:
        src = torch.randint(lo, vocab_size, (2, 12), device=device)
        a, b = model(src, x), model(src, x2)
    else:
        a, b = model(x), model(x2)
    ok = torch.allclose(a[:, : cut + 1], b[:, : cut + 1], atol=1e-5)
    changed = not torch.allclose(a[:, cut + 1:], b[:, cut + 1:], atol=1e-5)
    return ok and changed


@torch.no_grad()
def test_padding_mask(model, vocab_size, pad_id, cls_id, device):
    """Appending <pad> tokens must not change the encoder's <cls> prediction."""
    model.eval()
    x = torch.randint(5, vocab_size, (2, 10), device=device)
    x[:, 0] = cls_id
    padded = torch.cat([x, torch.full((2, 6), pad_id, device=device)], dim=1)
    return torch.allclose(model(x), model(padded), atol=1e-5)
