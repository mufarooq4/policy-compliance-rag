"""Shared helpers: seeding, JSON extraction from LLM output, caching, text normalisation."""
import json
import os
import random
import re

import numpy as np


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _balanced_span(text: str, start: int):
    """Return the end index of the JSON object/array that starts at `start` (handles strings/escapes)."""
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def extract_json(text: str, want: str = "any"):
    """Pull the first JSON object (or list) out of an LLM response. Returns None if nothing parses."""
    if text is None:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    starts = [m.start() for m in re.finditer(r"[\{\[]", text)]
    for s in starts:
        if want == "object" and text[s] != "{":
            continue
        if want == "list" and text[s] != "[":
            continue
        end = _balanced_span(text, s)
        if end is None:
            continue
        chunk = text[s:end]
        for candidate in (chunk, re.sub(r",\s*([\}\]])", r"\1", chunk)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    return None


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cached(path, fn, *extra_dirs):
    """Load `path` if it exists (or the same file name inside any of `extra_dirs`), else run fn() and save."""
    candidates = [path] + [os.path.join(d, os.path.basename(path)) for d in extra_dirs if d]
    for p in candidates:
        if os.path.exists(p):
            print(f"[cache] loaded {p}")
            obj = load_json(p)
            if p != path:
                save_json(obj, path)
            return obj
    obj = fn()
    save_json(obj, path)
    print(f"[cache] saved {path}")
    return obj


def norm_text(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[^a-z0-9%$.,' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def token_overlap(needle: str, hay: str) -> float:
    """Fraction of the needle's word tokens that appear in the haystack (bag-of-words recall)."""
    n = re.findall(r"[a-z0-9]+", needle.lower())
    if not n:
        return 0.0
    h = set(re.findall(r"[a-z0-9]+", hay.lower()))
    return sum(t in h for t in n) / len(n)


def evidence_in(evidence: str, chunk_text: str, thresh: float = 0.8) -> bool:
    if not evidence:
        return False
    if norm_text(evidence) in norm_text(chunk_text):
        return True
    return token_overlap(evidence, chunk_text) >= thresh
