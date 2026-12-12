"""Synthetic data pipelines driven by the teacher LLM (all outputs are cached to JSON and can be hand-edited)."""
import json
import os
import random
import re

from common.utils import evidence_in, extract_json, token_overlap
from phase2_rag.ingest import split_sentences
from phase2_rag.rag import build_messages, inline_citations, parse_output

INTENTS = {
    "Refund": "getting money back, returns, exchanges, cancellations, refund timelines, change of mind",
    "Privacy": "personal data collection, sharing with third parties, cookies, deleting an account, data rights",
    "Warranty": "repairs or replacement of defective products, warranty period, what damage is covered or excluded",
    "Liability": "who is responsible for losses or damages, limitation of liability, disclaimers, indemnity, disputes",
}
PRODUCTS = ["smartphone", "laptop", "headphones", "shoes", "dress", "refrigerator", "TV", "smartwatch", "tablet",
            "air fryer", "perfume", "gaming console", "charger", "camera", "mattress", "phone case", "book",
            "subscription", "online order", "washing machine"]


# --------------------------------------------------------------------------- Phase 1 data
STYLES = ["very short and casual (4-8 words)", "long and detailed (20-35 words), telling a small story",
          "an angry complaint", "polite and formal, like an email", "non-native English with small grammar mistakes",
          "mentions a second topic in passing, but the main need is clearly this intent",
          "Pakistani context (Daraz, rupees, cash on delivery, Karachi / Lahore / Islamabad)",
          "a question that never uses the obvious keyword - describe the situation instead"]

# Hand-written, never seen in training: tests the classifier on real phrasing (distribution shift check).
OOD_INTENT_TEST = [
    ("I changed my mind about the shoes, how do I send them back and get my money?", "Refund"),
    ("My order arrived late and I don't want it anymore, can I cancel and get paid back?", "Refund"),
    ("You charged me twice for one blender, please return the extra amount", "Refund"),
    ("What is the return window for a laptop I bought in the sale?", "Refund"),
    ("Do you sell my phone number to advertisers?", "Privacy"),
    ("How do I delete my account and all my data?", "Privacy"),
    ("Why am I seeing ads for things I searched for in your app?", "Privacy"),
    ("Who can see my home address after I place an order?", "Privacy"),
    ("My laptop screen died after 8 months, will you fix it for free?", "Warranty"),
    ("The headphones stopped charging after a few weeks, can I get a replacement unit?", "Warranty"),
    ("Is water damage on my phone covered?", "Warranty"),
    ("My fridge compressor failed in the second year, is that still covered?", "Warranty"),
    ("Your courier broke my glass table, who pays for the damage?", "Liability"),
    ("If your app leaks my card details, are you responsible?", "Liability"),
    ("The charger caught fire and burned my desk, can I claim compensation?", "Liability"),
    ("Can I take you to court in my own city if we have a dispute?", "Liability"),
]


def gen_intent_queries(teacher, per_intent=200, per_call=20, seed=0):
    rng = random.Random(seed)
    convs, labels = [], []
    for intent, desc in INTENTS.items():
        for i in range(max(1, per_intent // per_call + 1)):
            prods = ", ".join(rng.sample(PRODUCTS, 4))
            style = STYLES[i % len(STYLES)]
            convs.append([{"role": "user", "content":
                f"Write {per_call} different messages that customers send to an online store's support chat. "
                f"Every message must be about: {intent} ({desc}). Style: {style}. Mention products such as {prods}. "
                f"Do not start every message the same way and do not always use the word '{intent.lower()}'. "
                f"Return ONLY a JSON list of strings."}])
            labels.append(intent)
    outs = teacher.chat(convs, max_new_tokens=1200, temperature=0.95, desc="intent queries")
    data, seen = [], set()
    for intent, out in zip(labels, outs):
        items = extract_json(out, want="list") or []
        for t in items:
            if isinstance(t, str) and 3 <= len(t.split()) <= 45 and t.lower() not in seen:
                seen.add(t.lower())
                data.append({"text": t.strip(), "label": intent})
    return data


def select_clauses(chunks, n=800, seed=0):
    rng = random.Random(seed)
    cands = list({s for c in chunks for s in split_sentences(c["text"]) if 14 <= len(s.split()) <= 70})
    rng.shuffle(cands)
    return cands[:n]


def gen_plain_english(teacher, clauses):
    convs = [[{"role": "user", "content":
        "Rewrite this policy clause in plain, simple English that a 12-year-old understands. One sentence, at most "
        f"25 words, keep the key condition or number. Return only the sentence.\n\nClause: {c}"}] for c in clauses]
    outs = teacher.chat(convs, max_new_tokens=60, temperature=0.3, desc="plain english")
    pairs = []
    for c, o in zip(clauses, outs):
        o = (o or "").strip().strip('"').split("\n")[0]
        if 3 <= len(o.split()) <= 35:
            pairs.append({"clause": c, "plain": o})
    return pairs


# --------------------------------------------------------------------------- eval benchmark
LABEL_RULES = """Labels: "Yes" = allowed / covered in the situation described, with no extra condition. "No" = not allowed / excluded in that situation. "Conditional" = allowed ONLY IF a condition holds or an exception does not apply (the answer needs "if", "only if", "as long as", "provided that" or "unless"); list each condition as a short phrase taken from the passage."""

QGEN_INSTR = """You are building a test set for a consumer-policy question-answering assistant.
Policy: {title}
Section: {section}
Passage [{cid}]:
{text}

{rules}
Write ONE realistic question a customer could ask that is fully answered by this passage and whose correct label is "{want}". Make it an eligibility question ("Can I ...", "Am I eligible ...", "Is ... covered ...", "Will I get ...") describing a concrete personal situation, in your own words (do not copy the passage, do not mention "the passage").
Then answer it using ONLY the passage.
Return ONLY JSON:
{{"question": "...", "eligibility": "{want}", "answer": "1-3 sentences", "conditions": ["only for Conditional: each condition or exception"], "evidence_quote": "one sentence copied EXACTLY from the passage that supports the answer"}}
If this passage cannot support a "{want}" question, return {{"skip": true}}."""


_TAGS = re.compile(r"\s*\[[^\[\]]+\]")
_YES_COND = re.compile(r"^\W*yes\b[^.]*?\b(?:but\s+)?(?:only\s+if|as\s+long\s+as|provided(?:\s+that)?|if|unless)\b\s+(?P<c>[^.;,\[]+)", re.I)
_ANY_COND = re.compile(r"\b(?:only\s+if|as\s+long\s+as|provided\s+that)\b\s+(?P<c>[^.;,\[]+)", re.I)


def condition_from_answer(answer):
    """'Yes, if you have the receipt [X]' -> 'you have the receipt' (None if the answer is not conditional)."""
    text = _TAGS.sub("", answer or "")
    m = _YES_COND.search(text) or _ANY_COND.search(text)
    return m.group("c").strip(" ,") if m else None


def normalize_label(eligibility, conditions, chunk_text=None, answer=None, question=None, settled_overlap=0.6):
    """One labelling convention for benchmark AND training targets:
    - conditions only on Conditional answers; junk / ungrounded conditions dropped;
    - 'Yes' with real conditions -> Conditional;
    - v3: 'Yes, if ...' / '... only if ...' in the ANSWER with an empty conditions list -> Conditional, with the
      condition taken from the answer (v2 missed this: 18 of 60 validation targets said 'Yes, if' but were labelled Yes).
    - v4: a condition the QUESTION already states as met ("I have the receipt") is settled, not open ->
      the answer is Yes, not Conditional (v3 trained without this and over-predicted Conditional).
    Returns (eligibility, conditions) or (None, None) if the item is inconsistent."""
    def ok(c):
        if len(re.findall(r"[A-Za-z]{2,}", c)) < 3:          # fragments like "Bags & Luggage" are not conditions
            return False
        return chunk_text is None or token_overlap(c, chunk_text) >= 0.3
    conds = [str(c).strip() for c in conditions or [] if ok(str(c).strip())]
    if eligibility == "Yes" and not conds and answer:
        c = condition_from_answer(answer)
        if c is not None:
            if not ok(c):
                return None, None                            # conditional wording but no usable condition -> drop
            conds = [c]
    if question and eligibility in ("Yes", "Conditional"):
        conds = [c for c in conds if token_overlap(c, question) < settled_overlap]
        if not conds:
            return "Yes", []                                 # every condition is already met in the question
    if eligibility == "Yes" and conds:
        eligibility = "Conditional"
    if eligibility == "Conditional" and not conds:
        c = condition_from_answer(answer) if answer else None
        if c and ok(c):
            conds = [c]
        else:
            return None, None
    if eligibility in ("No", "Insufficient evidence"):
        conds = []
    return eligibility, conds


def pick_chunks(chunks, n, seed=0, exclude=(), min_words=60):
    """Round-robin over documents so every policy is represented."""
    rng = random.Random(seed)
    by_doc = {}
    for c in chunks:
        if c["n_words"] >= min_words and c["chunk_id"] not in exclude:
            by_doc.setdefault(c["doc_id"], []).append(c)
    for v in by_doc.values():
        rng.shuffle(v)
    picked, docs = [], list(by_doc)
    while len(picked) < n and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(picked) < n:
                picked.append(by_doc[d].pop())
    return picked


def gen_eval_inscope(teacher, chunks, n=40, seed=0, oversample=3):
    """Balanced benchmark: each candidate chunk is asked for a target label (Yes / No / Conditional in turn),
    answers are validated (evidence sentence must be in the chunk, conditions grounded), then the final set is
    drawn round-robin across labels so no label is starved (the first run had only 4 Conditional items)."""
    wants = ["Conditional", "No", "Yes"]
    cands = pick_chunks(chunks, int(n * oversample), seed=seed)
    targets = [wants[i % 3] for i in range(len(cands))]
    convs = [[{"role": "user", "content": QGEN_INSTR.format(title=c["title"], section=c["section"], cid=c["chunk_id"],
                                                             text=c["text"], rules=LABEL_RULES, want=w)}]
             for c, w in zip(cands, targets)]
    outs = teacher.chat(convs, max_new_tokens=400, temperature=0.4, desc="eval questions")
    pool = {w: [] for w in wants}
    used_chunks = set()
    for c, o in zip(cands, outs):
        obj = extract_json(o, want="object")
        if not isinstance(obj, dict) or obj.get("skip") or not obj.get("question"):
            continue
        if obj.get("eligibility") not in wants or not evidence_in(obj.get("evidence_quote", ""), c["text"]):
            continue                                     # reject items whose evidence is not really in the chunk
        elig, conds = normalize_label(obj["eligibility"], obj.get("conditions"), c["text"])
        if elig is None or c["chunk_id"] in used_chunks:
            continue
        used_chunks.add(c["chunk_id"])
        pool[elig].append({"question": obj["question"].strip(), "in_scope": True, "gold_chunk_id": c["chunk_id"],
                           "gold_doc_id": c["doc_id"], "gold_eligibility": elig, "gold_answer": obj.get("answer", ""),
                           "gold_conditions": conds, "evidence_quote": obj["evidence_quote"]})
    items = []
    while len(items) < n and any(pool.values()):
        for w in wants:
            if pool[w] and len(items) < n:
                items.append(pool[w].pop(0))
    for i, it in enumerate(items):
        it["qid"] = f"Q{i + 1:03d}"
    print("  benchmark labels:", {w: sum(it["gold_eligibility"] == w for it in items) for w in wants})
    return items


OOS_FOCUS = ["policies of airlines, hotels and travel agencies", "bank, credit card and loan terms",
             "car, health and home insurance", "telecom and internet service contracts",
             "medical, tax, immigration or investment advice", "general knowledge, maths, coding or chit-chat",
             "government rules and laws not written in a company policy", "food delivery and ride-hailing apps"]


def gen_oos_questions(teacher, titles, n=10, seed=0, per_call=15):
    """Questions the assistant must refuse (answers are NOT in the corpus)."""
    calls = max(1, -(-n // per_call) + 1)
    convs = [[{"role": "user", "content":
        f"A support assistant ONLY knows these policy documents: {', '.join(titles)}.\n"
        f"Write {per_call + 5} realistic user questions it must REFUSE because the answer is not in those documents. "
        f"Focus on: {OOS_FOCUS[(seed + i) % len(OOS_FOCUS)]}. Return ONLY a JSON list of strings."}]
        for i in range(calls)]
    outs = teacher.chat(convs, max_new_tokens=900, temperature=0.9, desc="oos questions")
    qs, seen = [], set()
    for o in outs:
        for q in (extract_json(o, want="list") or []):
            if isinstance(q, str) and q.lower() not in seen and len(q.split()) >= 3:
                seen.add(q.lower())
                qs.append(q.strip())
    rng = random.Random(seed)
    rng.shuffle(qs)
    return qs[:n]


def oos_items(questions, start=1):
    return [{"qid": f"O{start + i:03d}", "question": q, "in_scope": False, "gold_chunk_id": "", "gold_doc_id": "",
             "gold_eligibility": "Insufficient evidence", "gold_answer": "I could not find this in the provided policies.",
             "gold_conditions": [], "evidence_quote": ""} for i, q in enumerate(questions)]


# --------------------------------------------------------------------------- Phase 3 instruction data
SFT_QGEN = """Policy: {title} | Section: {section}
Passage:
{text}

Write {k} different realistic customer questions that this passage answers. Use concrete personal situations and your own words. Prefer eligibility questions (can I / am I eligible / is it covered / will I get). If the passage contains a condition, time limit or exception, make the FIRST question describe a situation where the answer depends on that condition but the question does not say whether it is met (never start a question with "Only if"). Return ONLY a JSON list of strings."""


def gen_sft_questions(teacher, chunks, exclude_ids, n_questions, per_chunk=2, seed=1):
    available = sum(1 for c in chunks if c["chunk_id"] not in set(exclude_ids) and c["n_words"] >= 40)
    if available == 0:
        raise ValueError("No chunks left for SFT questions - the corpus is too small; add more policy documents.")
    per_chunk = min(5, max(per_chunk, -(-n_questions // available)))      # small corpus -> more questions per chunk
    if available < 60:
        print(f"  ! only {available} training chunks available - consider adding more documents")
    picked = pick_chunks(chunks, n_questions // per_chunk + 5, seed=seed, exclude=set(exclude_ids), min_words=40)
    convs = [[{"role": "user", "content": SFT_QGEN.format(title=c["title"], section=c["section"], text=c["text"],
                                                          k=per_chunk)}] for c in picked]
    outs = teacher.chat(convs, max_new_tokens=300, temperature=0.8, desc="sft questions")
    qs = []
    for c, o in zip(picked, outs):
        for q in (extract_json(o, want="list") or [])[:per_chunk]:
            if isinstance(q, str) and len(q.split()) >= 4:
                qs.append({"question": q.strip(), "source_chunk": c["chunk_id"]})
    return qs[:n_questions]


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numbers_grounded(answer, ctx_text):
    """Every number in the answer (citation tags removed) must appear in the context: catches invented
    durations / amounts such as '24 hours' when the policy says 'promptly'."""
    have = set(_NUM.findall(ctx_text))
    return all(n in have for n in _NUM.findall(_TAGS.sub("", answer)))


def build_sft_examples(teacher, retriever, by_id, sft_qs, oos_qs, top_k=4, drop_gold_frac=0.12, seed=2,
                       verifier=None, nli_min=0.34, raw_cache=None):
    """(question + retrieved context) -> gold JSON answer written by the teacher under the SAME system prompt.
    v3 quality gates: label normalisation on the answer text, number grounding, and NLI claim support >= nli_min."""
    rng = random.Random(seed)
    contexts, kinds = [], []
    for item in sft_qs:
        hits, _ = retriever.search(item["question"], k=top_k)
        ids = [h["chunk_id"] for h in hits]
        if rng.random() < drop_gold_frac:                        # gold removed -> teacher must decide if still answerable
            ids = [i for i in ids if i != item["source_chunk"]]
            kind = "gold_removed"
        else:
            if item["source_chunk"] not in ids:
                ids = ids[:-1] + [item["source_chunk"]]
                rng.shuffle(ids)
            kind = "in_scope"
        contexts.append([by_id[i] for i in ids])
        kinds.append(kind)
    convs = [build_messages(it["question"], ctx) for it, ctx in zip(sft_qs, contexts)]
    if raw_cache and os.path.exists(raw_cache):           # raw teacher answers are cached so the gates can be re-tuned
        outs = json.load(open(raw_cache))
    else:
        outs = teacher.chat(convs, max_new_tokens=400, temperature=0.2, desc="sft answers")
        if raw_cache:
            json.dump(outs, open(raw_cache, "w"))
    examples = []
    drops = {"schema": 0, "bad_tag": 0, "no_citation": 0, "label": 0, "numbers": 0, "nli": 0}
    for it, ctx, kind, conv, out in zip(sft_qs, contexts, kinds, convs, outs):
        obj, valid, schema_ok = parse_output(out)
        if not schema_ok:
            drops["schema"] += 1
            continue
        ctx_ids = {c["chunk_id"] for c in ctx}
        cites = list(dict.fromkeys(obj["citations"] + inline_citations(obj["answer"])))
        if any(c not in ctx_ids for c in cites):
            drops["bad_tag"] += 1
            continue                                             # teacher hallucinated a tag -> drop example
        if obj["eligibility"] != "Insufficient evidence" and not cites:
            drops["no_citation"] += 1
            continue
        ctx_text = " ".join(c["text"] for c in ctx)
        elig, conds = normalize_label(obj["eligibility"], obj.get("conditions"), ctx_text, answer=obj["answer"],
                                      question=it["question"])
        if elig is None:
            drops["label"] += 1
            continue                                             # conditional wording without a grounded condition
        if elig != "Insufficient evidence":
            if not numbers_grounded(obj["answer"], ctx_text):
                drops["numbers"] += 1
                continue
            if verifier is not None:
                v = verifier.verify(obj["answer"], [c for c in ctx if c["chunk_id"] in cites])
                if v["support_ratio"] is not None and v["support_ratio"] < nli_min:
                    drops["nli"] += 1
                    continue
        gold = {"answer": obj["answer"], "eligibility": elig, "conditions": conds, "citations": cites}
        examples.append({"prompt": conv, "completion": [{"role": "assistant", "content": json.dumps(gold)}],
                         "kind": kind, "question": it["question"]})
    for q in oos_qs:                                             # negatives: irrelevant context -> refuse
        hits, _ = retriever.search(q, k=top_k)
        gold = {"answer": "I could not find this in the provided policies.", "eligibility": "Insufficient evidence",
                "conditions": [], "citations": []}
        examples.append({"prompt": build_messages(q, hits), "completion": [{"role": "assistant",
                         "content": json.dumps(gold)}], "kind": "out_of_scope", "question": q})
    print("  SFT quality gates - dropped:", drops, "| kept in-scope:", len(examples) - len(oos_qs))
    rng.shuffle(examples)
    return examples


# --------------------------------------------------------------------------- LLM-as-a-judge
JUDGE = """You grade a policy assistant's answer for FAITHFULNESS to the context only (not style).
Context:
{context}

Question: {question}
Answer: {answer}

Score 1-5: 5 = every claim is supported by the context; 3 = partly supported or important exception missing; 1 = contradicts or invents facts. A correct refusal when the context lacks the answer scores 5; a refusal when the context clearly contains the answer scores 2.
Return ONLY JSON: {{"score": <1-5>, "reason": "<short>"}}"""


def judge_faithfulness(teacher, items, by_id):
    convs = []
    for it in items:
        ctx = "\n\n".join(f"[{cid}] {by_id[cid]['text']}" for cid in it["retrieved"])
        convs.append([{"role": "user", "content": JUDGE.format(context=ctx, question=it["question"],
                                                               answer=it.get("answer", ""))}])
    outs = teacher.chat(convs, max_new_tokens=120, temperature=0.0, desc="llm judge")
    scores = []
    for o in outs:
        obj = extract_json(o, want="object") or {}
        try:
            scores.append(max(1, min(5, int(obj.get("score")))))
        except (TypeError, ValueError):
            m = re.search(r"[1-5]", o or "")
            scores.append(int(m.group()) if m else None)
    return scores
