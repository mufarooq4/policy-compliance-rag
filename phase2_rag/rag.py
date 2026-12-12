"""Phase 2 - grounded generation: citation-enforcing prompt, JSON parsing, guardrails, claim-level verification."""
import contextlib
import json
import re
import time

import torch

from common.utils import extract_json

ELIGIBILITY = ["Yes", "No", "Conditional", "Insufficient evidence"]
FALLBACK_ANSWER = "I could not find this in the provided policies."
CITE_RE = re.compile(r"\[([^\[\]]+)\]")
CHUNK_ID_RE = re.compile(r"^[A-Za-z0-9]+_Chunk\d+$")

SYSTEM_PROMPT = """You are a Legal & Policy Compliance Assistant for consumer policies (returns, refunds, warranties, privacy, liability).
Rules:
1. Use ONLY the context passages. Never use outside knowledge or guess.
2. End every factual sentence of "answer" with the tag of the passage that supports it, e.g. [DocA_Chunk3].
3. "eligibility" must be one of: "Yes" (allowed / covered as asked, with no extra condition), "No" (not allowed / excluded in the situation described), "Conditional" (allowed only if a condition holds or an exception does not apply - if your answer needs "if", "only if", "as long as", "provided that" or "unless", it is Conditional; list every condition in "conditions"), "Insufficient evidence" (the context does not answer the question). If the facts in the question already settle the condition, answer "Yes" or "No" instead of "Conditional". Use "conditions" ONLY for Conditional answers.
4. If the context does not answer the question, use eligibility "Insufficient evidence", answer "I could not find this in the provided policies.", and empty conditions and citations.
5. "citations" lists every passage tag used in the answer. Never invent tags.
Reply with ONLY one JSON object with keys in this order:
{"answer": "...", "eligibility": "...", "conditions": ["..."], "citations": ["..."]}"""

# One worked example (a made-up shop) that teaches the output format. Used identically for Base and PEFT runs.
FEWSHOT_USER = """Context:
[ShopX_Chunk2] (Policy: ShopX Returns | Section: Returns | Page 1)
Items may be returned within 7 days of delivery if they are unused and in the original packaging. Underwear and perishable goods cannot be returned.

Question: I bought a shirt 5 days ago and have not worn it. Can I return it?"""
FEWSHOT_ASSISTANT = json.dumps({
    "answer": "Yes, but only if the shirt is unused and still in its original packaging, and you return it within 7 days of delivery [ShopX_Chunk2].",
    "eligibility": "Conditional",
    "conditions": ["Return within 7 days of delivery", "Item unused and in original packaging"],
    "citations": ["ShopX_Chunk2"]})


ZEROSHOT_SYSTEM = """You are a consumer-policy assistant (returns, refunds, warranties, privacy, liability). No policy documents are available, so answer from general knowledge.
"eligibility" must be one of: "Yes", "No", "Conditional", "Insufficient evidence". Use "Insufficient evidence" if you cannot know the answer.
Reply with ONLY one JSON object with keys in this order:
{"answer": "...", "eligibility": "...", "conditions": ["..."], "citations": []}"""


def build_messages_zeroshot(question):
    """Config 1 of the benchmark: the open-weights LLM with NO retrieval (measures parametric-only behaviour)."""
    return [{"role": "system", "content": ZEROSHOT_SYSTEM}, {"role": "user", "content": f"Question: {question}"}]


def format_context(chunks):
    return "\n\n".join(
        f"[{c['chunk_id']}] (Policy: {c['title']} | Section: {c['section']} | Page {c['page']})\n{c['text']}"
        for c in chunks)


def build_messages(question, chunks, fewshot=True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if fewshot:
        msgs += [{"role": "user", "content": FEWSHOT_USER}, {"role": "assistant", "content": FEWSHOT_ASSISTANT}]
    msgs.append({"role": "user", "content": f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"})
    return msgs


def fallback_json(reason="low_similarity"):
    return {"answer": FALLBACK_ANSWER, "eligibility": "Insufficient evidence", "conditions": [], "citations": [],
            "guardrail": reason}


def inline_citations(text):
    found = []
    for grp in CITE_RE.findall(text or ""):
        for part in re.split(r"[,;]\s*", grp):
            part = part.strip()
            if CHUNK_ID_RE.match(part) and part not in found:
                found.append(part)
    return found


def parse_output(raw):
    """-> (obj or None, json_valid, schema_ok)."""
    obj = extract_json(raw, want="object")
    if not isinstance(obj, dict):
        return None, False, False
    schema_ok = (isinstance(obj.get("answer"), str) and obj.get("eligibility") in ELIGIBILITY
                 and isinstance(obj.get("conditions", []), list) and isinstance(obj.get("citations"), list)
                 and all(isinstance(c, str) for c in obj.get("citations", [])))
    return obj, True, schema_ok


_OPENER = re.compile(r"^(yes|no|unfortunately|however|also|additionally|so)\b[,.:;]?\s*(because\s+)?", re.I)


def split_claims(answer):
    """Answer -> checkable claims: tags removed, one claim per sentence, leading 'Yes,' / 'No, because' dropped."""
    text = re.sub(r"\s+([.,;:!?])", r"\1", CITE_RE.sub("", answer or ""))
    claims = []
    for p in re.split(r"(?<=[.!?])\s+", text):
        p = _OPENER.sub("", p.strip()).strip()
        if len(p.split()) >= 4:
            claims.append(p[0].upper() + p[1:])
    return claims


def premise_windows(text, max_words=120):
    """Split a chunk into single sentences and adjacent pairs (SummaC-style): short premises suit NLI models."""
    sents = [x.strip() for x in re.split(r"(?<=[.!?;])\s+", text) if len(x.split()) >= 3]
    wins = list(sents) + [sents[i] + " " + sents[i + 1] for i in range(len(sents) - 1)]
    return [w for w in wins if len(w.split()) <= max_words] or [text]


class ClaimVerifier:
    """BONUS: automated claim-level citation verification with an NLI cross-encoder.
    Each answer claim (hypothesis) is checked against every sentence / sentence pair of the passages it cites
    (premise); a claim counts as supported if ANY window entails it (max over windows, as in SummaC-ZS).
    Whole-chunk premises were too long for a small NLI model and scored ~0 even for correct claims."""

    def __init__(self, model_name="cross-encoder/nli-deberta-v3-small", device="cuda:0", batch_size=64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.device, self.batch_size = device, batch_size
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = labels.get("entailment", 1)
        print("NLI labels:", self.model.config.id2label, "-> entailment index", self.entail_idx)

    @torch.no_grad()
    def entail_prob(self, premises, hypotheses):
        enc = self.tok(premises, hypotheses, truncation="only_first", max_length=320, padding=True,
                       return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits.float(), -1)
        return probs[:, self.entail_idx].tolist()

    def verify(self, answer, cited_chunks, threshold=0.5):
        claims = split_claims(answer)
        if not claims or not cited_chunks:
            return {"claims": [], "support_ratio": None}
        windows = [w for ch in cited_chunks for w in premise_windows(ch["text"])]
        prem, hyp, owner = [], [], []
        for ci, cl in enumerate(claims):
            for w in windows:
                prem.append(w)
                hyp.append(cl)
                owner.append(ci)
        scores = []
        for b in range(0, len(prem), self.batch_size):
            scores += self.entail_prob(prem[b:b + self.batch_size], hyp[b:b + self.batch_size])
        best = [0.0] * len(claims)
        for o, sc in zip(owner, scores):
            best[o] = max(best[o], sc)
        res = [{"claim": c, "entailment": round(sc, 3), "supported": sc >= threshold} for c, sc in zip(claims, best)]
        return {"claims": res, "support_ratio": sum(r["supported"] for r in res) / len(res)}


class RAGSystem:
    """retrieve -> similarity guardrail -> grounded JSON generation -> citation filter -> claim verification."""

    def __init__(self, retriever, model, tokenizer, top_k=4, threshold=0.5, mode="hybrid", verifier=None,
                 max_new_tokens=320):
        self.r, self.model, self.tok = retriever, model, tokenizer
        self.top_k, self.threshold, self.mode = top_k, threshold, mode
        self.verifier, self.max_new_tokens = verifier, max_new_tokens
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def _adapter_ctx(self, use_adapter):
        """False/None -> base weights only; "r8" -> activate that named adapter; True -> current adapter."""
        if not use_adapter:
            return self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else contextlib.nullcontext()
        if isinstance(use_adapter, str) and hasattr(self.model, "set_adapter"):
            self.model.set_adapter(use_adapter)
        return contextlib.nullcontext()

    @torch.no_grad()
    def generate(self, message_lists, use_adapter=True, batch_size=8):
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
        outs = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        dev = next(self.model.parameters()).device
        with self._adapter_ctx(use_adapter):
            for b in range(0, len(order), batch_size):
                idx = order[b: b + batch_size]
                enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(dev)
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
                texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for i, t in zip(idx, texts):
                    outs[i] = t.strip()
        return outs

    def answer_batch(self, questions, use_adapter=True, top_k=None, batch_size=8, verify=True):
        top_k = top_k or self.top_k
        results, to_gen = [], []
        for q in questions:
            t0 = time.time()
            hits, conf = self.r.search(q, k=top_k, mode=self.mode)
            res = {"question": q, "retrieved": [h["chunk_id"] for h in hits], "confidence": conf,
                   "hits": hits, "t_retrieve": time.time() - t0}
            if conf < self.threshold:                               # guardrail 1: similarity-threshold fallback
                res.update(raw="", json_valid=True, schema_ok=True, **fallback_json("low_similarity"))
            else:
                to_gen.append(len(results))
            results.append(res)
        t0 = time.time()
        raws = self.generate([build_messages(results[i]["question"], results[i]["hits"]) for i in to_gen],
                             use_adapter=use_adapter, batch_size=batch_size)
        per_q = (time.time() - t0) / max(1, len(to_gen))
        for i, raw in zip(to_gen, raws):
            res = results[i]
            obj, valid, schema_ok = parse_output(raw)
            res.update(raw=raw, json_valid=valid, schema_ok=schema_ok, t_generate=per_q)
            if obj is None:                                          # guardrail 2: unparseable output -> safe fallback
                res.update(fallback_json("format_error"))
                continue
            elig = obj.get("eligibility") if obj.get("eligibility") in ELIGIBILITY else "Insufficient evidence"
            cited = [c for c in obj.get("citations", []) if isinstance(c, str)] + inline_citations(obj.get("answer", ""))
            cited = list(dict.fromkeys(cited))
            res["raw_citations"] = cited
            res["hallucinated_citations"] = [c for c in cited if c not in res["retrieved"]]
            res.update(answer=str(obj.get("answer", "")), eligibility=elig,
                       conditions=[str(c) for c in obj.get("conditions", []) if c] if isinstance(obj.get("conditions"), list) else [],
                       citations=[c for c in cited if c in res["retrieved"]],   # guardrail 3: drop invented tags
                       guardrail=None)
        if verify and self.verifier is not None:
            for res in results:
                if res["eligibility"] != "Insufficient evidence" and res["citations"]:
                    cited_chunks = [h for h in res["hits"] if h["chunk_id"] in res["citations"]]
                    res["verification"] = self.verifier.verify(res["answer"], cited_chunks)
                else:
                    res["verification"] = {"claims": [], "support_ratio": None}
        for res in results:
            res.pop("hits", None)
        return results

    def answer_zeroshot(self, questions, use_adapter=False, batch_size=8):
        t0 = time.time()
        raws = self.generate([build_messages_zeroshot(q) for q in questions], use_adapter=use_adapter,
                             batch_size=batch_size)
        per_q = (time.time() - t0) / max(1, len(questions))
        results = []
        for q, raw in zip(questions, raws):
            obj, valid, schema_ok = parse_output(raw)
            res = {"question": q, "retrieved": [], "confidence": None, "raw": raw, "json_valid": valid,
                   "schema_ok": schema_ok, "t_retrieve": 0.0, "t_generate": per_q, "guardrail": None,
                   "verification": {"claims": [], "support_ratio": None}}
            if obj is None:
                res.update(fallback_json("format_error"))
            else:
                elig = obj.get("eligibility") if obj.get("eligibility") in ELIGIBILITY else "Insufficient evidence"
                conds = obj.get("conditions") if isinstance(obj.get("conditions"), list) else []
                res.update(answer=str(obj.get("answer", "")), eligibility=elig, conditions=[str(c) for c in conds if c],
                           citations=[], raw_citations=[], hallucinated_citations=[])
            results.append(res)
        return results

    def answer(self, question, use_adapter=True, top_k=None):
        return self.answer_batch([question], use_adapter=use_adapter, top_k=top_k, batch_size=1)[0]
