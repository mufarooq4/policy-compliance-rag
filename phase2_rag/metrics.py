"""Phase 2/3 - retrieval and generation metrics + failure root-cause tagging (Track 2 rubric metrics)."""
import numpy as np

from common.utils import evidence_in


def is_relevant(chunk, item):
    """A retrieved chunk counts as relevant if it is the gold chunk OR contains the gold evidence sentence
    (overlapping chunks can legitimately hold the same clause)."""
    return chunk["chunk_id"] == item["gold_chunk_id"] or evidence_in(item.get("evidence_quote", ""), chunk["text"])


def retrieval_metrics(retriever, items, ks=(1, 3, 5, 10), mode="hybrid"):
    inscope = [it for it in items if it["in_scope"]]
    kmax = max(ks)
    hits_at = {k: 0 for k in ks}
    rr = []
    for it in inscope:
        res, _ = retriever.search(it["question"], k=kmax, mode=mode)
        ranks = [r["rank"] for r in res if is_relevant(r, it)]
        first = min(ranks) if ranks else None
        rr.append(1 / first if first else 0.0)
        for k in ks:
            hits_at[k] += int(first is not None and first <= k)
    n = max(1, len(inscope))
    out = {f"Recall@{k}": hits_at[k] / n for k in ks}
    out["MRR"] = float(np.mean(rr)) if rr else 0.0
    return out


def generation_metrics(results, items, by_id, rouge=None, bertscore=None, judge_scores=None, verifier=None):
    """results[i] answers items[i]. Returns (summary dict, per-item rows)."""
    rows = []
    for res, it in zip(results, items):
        gold_rel = [cid for cid in res["retrieved"] if is_relevant(by_id[cid], it)] if it["in_scope"] else []
        cited = res.get("citations", [])
        pred_refused = res["eligibility"] == "Insufficient evidence"
        row = {"qid": it["qid"], "question": it["question"], "in_scope": it["in_scope"],
               "gold_eligibility": it["gold_eligibility"], "pred_eligibility": res["eligibility"],
               "json_valid": res["json_valid"], "schema_ok": res["schema_ok"], "guardrail": res.get("guardrail"),
               "retrieved": res["retrieved"], "gold_chunk_id": it["gold_chunk_id"], "gold_retrieved": bool(gold_rel),
               "citations": cited, "hallucinated_citations": res.get("hallucinated_citations", []),
               "answer": res.get("answer", ""), "gold_answer": it["gold_answer"],
               "conditions": res.get("conditions", []), "gold_conditions": it.get("gold_conditions", []),
               "support_ratio": (res.get("verification") or {}).get("support_ratio"),
               "confidence": res["confidence"]}
        row["eligibility_correct"] = row["pred_eligibility"] == row["gold_eligibility"]
        if it["in_scope"] and cited:
            row["citation_precision"] = sum(is_relevant(by_id[c], it) for c in cited) / len(cited)
        else:
            row["citation_precision"] = None
        row["citation_hit"] = bool(it["in_scope"] and any(is_relevant(by_id[c], it) for c in cited))
        row["missed_exception"] = (it["in_scope"] and it["gold_eligibility"] == "Conditional"
                                   and (row["pred_eligibility"] != "Conditional" or not row["conditions"]))
        row["refused"] = pred_refused
        row["root_cause"] = root_cause(row)
        rows.append(row)

    ins = [r for r in rows if r["in_scope"]]
    oos = [r for r in rows if not r["in_scope"]]
    cond = [r for r in ins if r["gold_eligibility"] == "Conditional"]
    gen = [r for r in rows if r["guardrail"] != "low_similarity"]   # outputs that actually came from the LLM

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else float("nan")

    summary = {
        "JSON validity (LLM outputs)": mean([r["json_valid"] for r in gen]),
        "Schema compliance (LLM outputs)": mean([r["schema_ok"] for r in gen]),
        "Eligibility accuracy (in-scope)": mean([r["eligibility_correct"] for r in ins]),
        "Exact clause citation precision": mean([r["citation_precision"] for r in ins]),
        "Citation hit rate (gold clause cited)": mean([r["citation_hit"] for r in ins]),
        "Hallucinated citation rate": mean([bool(r["hallucinated_citations"]) for r in gen]),
        "Missed policy exceptions (of Conditional)": mean([r["missed_exception"] for r in cond]),
        "Refusal accuracy (out-of-scope)": mean([r["refused"] for r in oos]),
        "False refusal rate (in-scope)": mean([r["refused"] for r in ins]),
        "Claim support ratio (NLI)": mean([r["support_ratio"] for r in ins]),
    }
    answered = [r for r in ins if not r["refused"]]
    if rouge is not None and answered:
        summary["ROUGE-L F1 (in-scope answered)"] = mean(
            [rouge.score(r["gold_answer"], strip_tags(r["answer"]))["rougeL"].fmeasure for r in answered])
    if bertscore is not None and answered:
        _, _, f1 = bertscore([strip_tags(r["answer"]) for r in answered], [r["gold_answer"] for r in answered])
        summary["BERTScore F1 (in-scope answered)"] = float(f1.mean())
    if verifier is not None:
        # config-independent faithfulness: are the answer's claims entailed by the GOLD clause? (works without RAG too)
        for r, it in zip(rows, items):
            r["gold_support"] = None
            if it["in_scope"] and not r["refused"] and r["answer"]:
                r["gold_support"] = verifier.verify(r["answer"], [by_id[it["gold_chunk_id"]]])["support_ratio"]
        summary["Faithfulness to gold clause (NLI)"] = mean([r["gold_support"] for r in rows])
    if judge_scores is not None:
        for r, s in zip(rows, judge_scores):
            r["judge_score"] = s
        summary["LLM-judge faithfulness (1-5)"] = mean(judge_scores)
    return summary, rows


def strip_tags(text):
    import re
    return re.sub(r"\s*\[[^\[\]]+\]", "", text or "").strip()


def root_cause(r):
    """Diagnose WHY an item failed (first matching reason)."""
    if not r["in_scope"]:
        return "ok" if r["refused"] else "oos_answered (hallucination risk)"
    if not r["retrieved"]:
        return "ok (no retrieval)" if r["eligibility_correct"] else "no_retrieval: parametric answer wrong"
    if r["guardrail"] == "low_similarity":
        return "false_refusal: similarity threshold"
    if not r["json_valid"] or not r["schema_ok"]:
        return "format_error"
    if not r["gold_retrieved"]:
        return "retrieval_miss" if not r["eligibility_correct"] else "ok (answered from another clause)"
    if r["refused"]:
        return "false_refusal: LLM ignored relevant context"
    if r["missed_exception"]:
        return "missed_exception"
    if not r["eligibility_correct"]:
        return "wrong_eligibility (reasoning)"
    if r["hallucinated_citations"]:
        return "hallucinated_citation"
    if not r["citation_hit"]:
        return "citation_error (wrong clause)"
    if r["support_ratio"] is not None and r["support_ratio"] < 0.5:
        return "unsupported_claims"
    return "ok"
