"""Rank & benchmarking suite: LoRA-rank training analysis + multi-configuration benchmark + report tables.

Configurations (same 50-question benchmark, same prompt, greedy decoding):
  1. Zero-shot open-weights LLM, no RAG          2. Base LLM + Phase 2 RAG
  3..n. QLoRA adapters (r = 4 / 8 / 16 [/ attention-only]) + Phase 2 RAG
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from phase2_rag import metrics as p2m


# --------------------------------------------------------------------------- LoRA parameter maths
def expected_lora_params(model_config, r, target_modules):
    """Analytical count: each adapted Linear(d_in -> d_out) adds r * (d_in + d_out) parameters (A: r x d_in, B: d_out x r)."""
    c = model_config
    h, inter, L = c.hidden_size, c.intermediate_size, c.num_hidden_layers
    head_dim = getattr(c, "head_dim", None) or h // c.num_attention_heads
    kv = c.num_key_value_heads * head_dim
    shapes = {"q_proj": (h, c.num_attention_heads * head_dim), "k_proj": (h, kv), "v_proj": (h, kv),
              "o_proj": (c.num_attention_heads * head_dim, h), "gate_proj": (h, inter), "up_proj": (h, inter),
              "down_proj": (inter, h)}
    return L * sum(r * (shapes[m][0] + shapes[m][1]) for m in target_modules)


def load_rank_logs(run_dirs):
    logs = {}
    for name, d in run_dirs.items():
        p = os.path.join(d, "training_log.json")
        if os.path.exists(p):
            with open(p) as f:
                logs[name] = json.load(f)
    return logs


def rank_table(logs, model_config=None):
    rows = []
    for name, lg in logs.items():
        h = lg["log_history"]
        tr = [x["loss"] for x in h if "loss" in x]
        ev = [x["eval_loss"] for x in h if "eval_loss" in x]
        row = {"run": name, "r": lg["lora_r"], "alpha": lg["lora_alpha"], "alpha/r": lg["lora_scaling_alpha_over_r"],
               "targets": lg["target"], "trainable params (M)": lg["trainable_params"] / 1e6,
               "trainable %": lg["trainable_pct"], "adapter (MB)": lg.get("adapter_size_mb", np.nan),
               "peak train VRAM (MB)": lg.get("peak_vram_mb", np.nan),
               "time / epoch (min)": lg.get("time_per_epoch_s", np.nan) / 60,
               "final train loss": float(np.mean(tr[-3:])) if tr else np.nan,
               "best val loss": min(ev) if ev else np.nan,
               "final val loss": lg.get("final_eval_loss", ev[-1] if ev else np.nan)}
        if model_config is not None:
            row["analytical params (M)"] = expected_lora_params(model_config, lg["lora_r"], lg["target_modules"]) / 1e6
        rows.append(row)
    return pd.DataFrame(rows).set_index("run").sort_values(["targets", "r"])


def plot_rank_curves(logs, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    colors = ["#1A4A6E", "#C8A84B", "#2E8B57", "#B03A2E", "#6C3483", "#555555"]
    for (name, lg), col in zip(logs.items(), colors):
        h = lg["log_history"]
        tr = [(x["epoch"], x["loss"]) for x in h if "loss" in x]
        ev = [(x["epoch"], x["eval_loss"]) for x in h if "eval_loss" in x]
        label = f"{name} (r={lg['lora_r']}, α={lg['lora_alpha']})"
        if tr:
            e, l = zip(*tr)
            k = max(1, len(l) // 15)
            smooth = np.convolve(l, np.ones(k) / k, mode="valid")
            ax[0].plot(e[k - 1:], smooth, color=col, label=label)
        if ev:
            ax[1].plot(*zip(*ev), "o-", color=col, label=label)
    for a, t in zip(ax, ["Training loss (smoothed)", "Validation loss"]):
        a.set_title(t); a.set_xlabel("epoch"); a.set_ylabel("loss on completion tokens"); a.grid(alpha=.3); a.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()


# --------------------------------------------------------------------------- running one configuration
def gpu_mb(fn):
    """Run fn() and return (result, peak allocated MB during the call)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0)
    out = fn()
    peak = torch.cuda.max_memory_allocated(0) / 2 ** 20 if torch.cuda.is_available() else 0.0
    return out, peak


def run_config(rag, questions, kind, adapter, batch_size=8):
    if kind == "zeroshot":
        return rag.answer_zeroshot(questions, use_adapter=adapter, batch_size=batch_size)
    return rag.answer_batch(questions, use_adapter=adapter, batch_size=batch_size)


def measure_latency(rag, questions, kind, adapter, n=10):
    """Single-query end-to-end latency (retrieval + generation + verification), batch size 1, in ms."""
    times = []
    for q in questions[:n]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_config(rag, [q], kind, adapter, batch_size=1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t0))
    return float(np.mean(times)), float(np.percentile(times, 95))


def generation_speed(rag, message_lists, adapter):
    """Generation ONLY (no retrieval, no verification), batch size 1 -> ms per generated token.
    Separates adapter overhead from answer length: fine-tuned models answer more often, so end-to-end
    latency alone would confound 'slower model' with 'more work done'."""
    total_ms, total_tok = 0.0, 0
    for m in message_lists:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = rag.generate([m], use_adapter=adapter, batch_size=1)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_ms += 1000 * (time.perf_counter() - t0)
        total_tok += max(1, len(rag.tok(out)["input_ids"]))
    return {"ms_per_token": total_ms / max(1, total_tok), "tokens_per_answer": total_tok / max(1, len(message_lists))}


# --------------------------------------------------------------------------- report tables
SECTIONS = {
    "Retrieval": ["Recall@1", "Recall@k", "MRR"],
    "Generation & grounding": [
        "JSON validity (LLM outputs)", "Schema compliance (LLM outputs)", "Eligibility accuracy (in-scope)",
        "Exact clause citation precision", "Citation hit rate (gold clause cited)", "Hallucinated citation rate",
        "Missed policy exceptions (of Conditional)", "Refusal accuracy (out-of-scope)", "False refusal rate (in-scope)",
        "Faithfulness to gold clause (NLI)", "Claim support ratio (NLI)", "ROUGE-L F1 (in-scope answered)",
        "BERTScore F1 (in-scope answered)", "LLM-judge faithfulness (1-5)"],
    "Efficiency": ["Latency mean (ms/query, bs=1)", "Latency p95 (ms/query, bs=1)", "Throughput (ms/query, bs=8)",
                   "Peak inference VRAM (MB)", "Weights footprint (MB)"],
}
LOWER_BETTER = {"Hallucinated citation rate", "Missed policy exceptions (of Conditional)",
                "False refusal rate (in-scope)", "Latency mean (ms/query, bs=1)", "Latency p95 (ms/query, bs=1)",
                "Throughput (ms/query, bs=8)", "Peak inference VRAM (MB)", "Weights footprint (MB)"}
PERCENT_ROWS = {"Recall@1", "Recall@k"} | (set(SECTIONS["Generation & grounding"]) - {"LLM-judge faithfulness (1-5)"})


def build_table(summaries):
    """summaries: {config_label: {metric: value}} -> tidy DataFrame (rows = metrics with section, cols = configs)."""
    idx, data = [], []
    for sec, mets in SECTIONS.items():
        for m in mets:
            if any(m in s for s in summaries.values()):
                idx.append((sec, m))
                data.append([summaries[c].get(m, np.nan) for c in summaries])
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["section", "metric"]),
                        columns=list(summaries))


def _fmt(metric, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if metric in PERCENT_ROWS:
        return f"{100 * v:.1f}"
    if "MB" in metric or "ms" in metric:
        return f"{v:,.0f}"
    return f"{v:.2f}"


def _best(metric, vals):
    nums = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if len(nums) < 2 or len(set(round(float(x), 6) for x in nums)) == 1:
        return None
    return min(nums) if metric in LOWER_BETTER else max(nums)


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    cur = None
    for (sec, m), row in df.iterrows():
        if sec != cur:
            lines.append(f"| **{sec}** |" + " |" * len(cols))
            cur = sec
        best = _best(m, list(row.values))
        cells = [f"**{_fmt(m, v)}**" if best is not None and v == best else _fmt(m, v) for v in row.values]
        arrow = "↓" if m in LOWER_BETTER else "↑"
        unit = " (%)" if m in PERCENT_ROWS else ""
        lines.append(f"| {m}{unit} {arrow} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _tex(s):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("α", r"$\alpha$"), ("≤", r"$\le$"), ("->", r"$\rightarrow$")]:
        s = s.replace(a, b)
    return s


def short_label(c):
    return (c.replace(" (no RAG)", "").replace("QLoRA ", "").replace(" + RAG", "+RAG").replace("_attn", "-attn"))


def to_latex(df, caption, label):
    """IEEE-ready booktabs table spanning both columns, scaled to \\textwidth.
    Preamble needs: \\usepackage{booktabs} and \\usepackage{graphicx}."""
    cols = list(df.columns)
    out = [r"\begin{table*}[t]", r"\centering", r"\caption{" + _tex(caption) + "}", r"\label{" + label + "}",
           r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Metric & " + " & ".join(r"\textbf{" + _tex(short_label(c)) + "}" for c in cols) + r" \\", r"\midrule"]
    cur = None
    for (sec, m), row in df.iterrows():
        if sec != cur:
            if cur is not None:
                out.append(r"\midrule")
            out.append(r"\multicolumn{" + str(len(cols) + 1) + r"}{l}{\textit{" + _tex(sec) + r"}} \\")
            cur = sec
        best = _best(m, list(row.values))
        cells = [(r"\textbf{" + _fmt(m, v) + "}") if best is not None and v == best else _fmt(m, v) for v in row.values]
        arrow = r"$\downarrow$" if m in LOWER_BETTER else r"$\uparrow$"
        unit = r" (\%)" if m in PERCENT_ROWS else ""
        out.append(r"\quad " + _tex(m) + unit + " " + arrow + " & " + " & ".join(c.replace(",", "{,}") for c in cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(out)


RANK_COLS = {"r": "$r$", "alpha": r"$\alpha$", "targets": "Targets", "trainable params (M)": "Params (M)",
             "trainable %": r"Train.\ \%", "adapter (MB)": "Adapter MB", "peak train VRAM (MB)": "Peak VRAM MB",
             "time / epoch (min)": "min/epoch", "final train loss": "Train loss", "best val loss": "Val loss"}


def rank_table_latex(df, caption="LoRA rank ablation (QLoRA, 4-bit NF4 base, T4 GPU). alpha = 2r.", label="tab:rank"):
    keep = [c for c in RANK_COLS if c in df]
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + _tex(caption) + "}", r"\label{" + label + "}",
             r"\footnotesize", r"\begin{tabular}{l" + "c" * len(keep) + "}", r"\toprule",
             "Run & " + " & ".join(RANK_COLS[c] for c in keep) + r" \\", r"\midrule"]
    for name, row in df.iterrows():
        vals = []
        for c in keep:
            v = row[c]
            if isinstance(v, str):
                vals.append(_tex(v.replace("attn_mlp", "attn+MLP")))
            elif c in ("r", "alpha") or "MB" in c:
                vals.append(f"{v:.0f}")
            elif "loss" in c or c == "trainable %":
                vals.append(f"{v:.3f}")
            else:
                vals.append(f"{v:.2f}")
        lines.append(_tex(str(name).replace("_attn", "-attn")) + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)
