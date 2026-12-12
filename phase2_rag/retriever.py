"""Phase 2 - dense (bge + FAISS), sparse (BM25) and hybrid (Reciprocal Rank Fusion) retrieval."""
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import embed_text

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_STOP = set("""a an the and or of to in on for with is are was were be been it its this that these those i me my you
your we our us they their them he she his her at by from as if can could would should will do does did not no
so but than then there here what which who whom how when where why about into over under any all some""".split())


def bm25_tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class HybridRetriever:
    def __init__(self, chunks, embedder, batch_size=64):
        self.chunks = chunks
        self.ids = [c["chunk_id"] for c in chunks]
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.embedder = embedder
        texts = [embed_text(c) for c in chunks]
        # dense index: L2-normalised vectors + inner product == cosine similarity
        self.emb = embedder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False).astype("float32")
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        # sparse index
        self.bm25 = BM25Okapi([bm25_tokens(t) for t in texts])

    def encode_query(self, q):
        return self.embedder.encode([BGE_QUERY_PREFIX + q], normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False).astype("float32")

    def dense(self, q, k):
        qv = self.encode_query(q)
        sims, idx = self.index.search(qv, min(k, len(self.ids)))
        return [(self.ids[i], float(s)) for i, s in zip(idx[0], sims[0]) if i >= 0], qv

    def sparse(self, q, k):
        scores = self.bm25.get_scores(bm25_tokens(q))
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]

    def search(self, q, k=4, mode="hybrid", pool=50, rrf_k=60):
        """Returns (results, confidence). confidence = best dense cosine similarity (used by the fallback)."""
        dense_hits, qv = self.dense(q, pool if mode == "hybrid" else k)
        confidence = dense_hits[0][1] if dense_hits else 0.0
        if mode == "dense":
            ranked = dense_hits[:k]
        elif mode == "bm25":
            ranked = self.sparse(q, k)
        else:
            fused = {}
            for rank, (cid, _) in enumerate(dense_hits):
                fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
            for rank, (cid, _) in enumerate(self.sparse(q, pool)):
                fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for r, (cid, score) in enumerate(ranked):
            i = self.pos[cid]
            out.append({**self.by_id[cid], "rank": r + 1, "score": score,
                        "dense_sim": float(self.emb[i] @ qv[0])})
        return out, confidence
