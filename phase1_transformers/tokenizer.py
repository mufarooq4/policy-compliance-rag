"""Phase 1 - word-level tokenizer written from scratch (no pretrained tokenizer)."""
import json
import re
from collections import Counter

PAD, UNK, BOS, EOS, CLS = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>"
SPECIALS = [PAD, UNK, BOS, EOS, CLS]
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


class WordTokenizer:
    """Lower-cases text, splits into words / numbers / punctuation, maps tokens to integer ids."""

    def __init__(self):
        self.itos = list(SPECIALS)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    # ids of the special tokens
    pad_id = property(lambda self: self.stoi[PAD])
    unk_id = property(lambda self: self.stoi[UNK])
    bos_id = property(lambda self: self.stoi[BOS])
    eos_id = property(lambda self: self.stoi[EOS])
    cls_id = property(lambda self: self.stoi[CLS])

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenize(text: str):
        text = text.lower().replace("’", "'").replace("‘", "'")
        return _TOKEN_RE.findall(text)

    def build_vocab(self, texts, min_freq: int = 2, max_size: int = 12000):
        counts = Counter(tok for t in texts for tok in self.tokenize(t))
        for tok, c in counts.most_common():
            if c < min_freq or len(self.itos) >= max_size:
                break
            if tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
        return self

    def encode(self, text, add_cls=False, add_bos=False, add_eos=False, max_len=None):
        ids = [self.stoi.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_cls:
            ids = [self.cls_id] + ids
        if add_bos:
            ids = [self.bos_id] + ids
        if max_len is not None:
            ids = ids[: max_len - (1 if add_eos else 0)]
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=True):
        toks = []
        for i in ids:
            i = int(i)
            if i == self.eos_id and skip_special:
                break
            t = self.itos[i] if 0 <= i < len(self.itos) else UNK
            if skip_special and t in SPECIALS:
                continue
            toks.append(t)
        s = " ".join(toks)
        return re.sub(r" ([.,;:!?%)])", r"\1", s).replace("( ", "(")

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path) as f:
            tok.itos = json.load(f)
        tok.stoi = {t: i for i, t in enumerate(tok.itos)}
        return tok
