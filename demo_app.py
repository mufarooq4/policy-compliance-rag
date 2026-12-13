"""Live demo of the DS462 policy compliance assistant (Phase 2 RAG + Phase 3 QLoRA adapter).

Runs locally on a small GPU (4 GB is enough: 4-bit Qwen2.5-1.5B + one LoRA adapter) or on CPU.
The retriever (bge-small) and the NLI verifier run on the CPU so the GPU only holds the generator.

    python demo_app.py              # GPU if available, else CPU
    python demo_app.py --cpu        # force CPU (slow: ~30-60 s per answer)

Run it from the project root (the folder that contains phase2_rag/ and data/chunks.json).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# transformers auto-loads optional "hub kernels" (e.g. liger-kernels) when the `kernels` package is installed;
# they need Triton, which does not exist on Windows. Hiding the package makes transformers use plain PyTorch.
sys.modules["kernels"] = None
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402


def _disable_hub_kernels():
    """Recent transformers versions try to swap in "hub kernels" (Triton-based) when loading any model.
    Triton does not exist on Windows, so turn the feature into a no-op: models run on plain PyTorch."""
    try:
        import transformers.modeling_utils as mu
        if hasattr(mu.PreTrainedModel, "set_use_kernels"):
            mu.PreTrainedModel.set_use_kernels = lambda self, *a, **k: None
    except Exception as e:                       # older transformers: nothing to disable
        print("note: could not patch hub kernels:", e)


_disable_hub_kernels()

GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMB_MODEL = "BAAI/bge-small-en-v1.5"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
THRESHOLD = 0.71          # tuned on the dev split in the notebook
TOP_K = 4

EXAMPLES = [
    # normal questions the adapter answers correctly (and the base model gets wrong)
    "Can I get a refund for an order paid with Cash on Delivery (COD) to my Daraz Wallet?",
    "Can I get a refund for a game I bought by mistake if I haven't started playing it yet?",
    "Can I get a refund if I received a box of expired cookies from Grocer's Shop on Daraz?",
    "Can I request a refund for my monthly subscription to the Steam Workshop after I only accessed one game out of the subscription?",
    "Can I use my PayPal account to make a donation on a Mozilla website?",
    # out-of-scope: refused by the similarity threshold before the LLM is called
    "What is the capital of France?",
    "What are the conditions for early repayment of a home loan with Home Loan Provider Z?",
    # known failure cases from the error analysis
    "Can I get a refund for a bundle that includes a game and some DLC, where I've played the game for 1.5 hours but haven't used the DLC?",
    "Can I request a refund to my Citibank account if I have an active account with some balance?",
]

def load_system(force_cpu=False, adapter_dir=None):
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from phase2_rag.retriever import HybridRetriever
    from phase2_rag.rag import RAGSystem, ClaimVerifier

    use_gpu = torch.cuda.is_available() and not force_cpu
    print(f"[1/4] Device for the LLM: {'GPU ' + torch.cuda.get_device_name(0) if use_gpu else 'CPU'}")

    chunks = json.load(open(os.path.join(ROOT, "data", "chunks.json"), encoding="utf-8"))
    print(f"[2/4] Indexing {len(chunks)} chunks with {EMB_MODEL} on CPU (about a minute the first time)...")
    t = time.time()
    embedder = SentenceTransformer(EMB_MODEL, device="cpu")
    retriever = HybridRetriever(chunks, embedder, batch_size=32)
    print(f"      done in {time.time() - t:.0f} s")

    print(f"[3/4] Loading {GEN_MODEL} ({'4-bit NF4' if use_gpu else 'float32 on CPU'})...")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    if use_gpu:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        kw = dict(quantization_config=bnb, device_map={"": 0})
        dt = torch.float16
    else:
        kw = dict(device_map={"": "cpu"})
        dt = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, dtype=dt, **kw)
    except TypeError:                                   # older transformers
        model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype=dt, **kw)
    adapter_dir = adapter_dir or os.path.join(ROOT, "phase3_peft", "rank_r8", "adapter")
    model = PeftModel.from_pretrained(model, adapter_dir, adapter_name="r8").eval()
    if use_gpu:
        print(f"      GPU memory in use: {torch.cuda.memory_allocated() / 2**20:.0f} MB")

    print(f"[4/4] Loading NLI verifier {NLI_MODEL} on CPU...")
    verifier = ClaimVerifier(NLI_MODEL, device="cpu", batch_size=32)
    rag = RAGSystem(retriever, model, tok, top_k=TOP_K, threshold=THRESHOLD, mode="hybrid", verifier=verifier,
                    max_new_tokens=320)
    return rag, retriever


UI_DIR = os.path.join(ROOT, "demo_ui")
UI_VERSION = "v3 (dimmed horizon, glass hero)"
VERDICT_CLASS = {"Yes": "yes", "No": "no", "Conditional": "conditional", "Insufficient evidence": "insufficient"}
EXAMPLE_GROUPS = [
    ("Answered from the policies", EXAMPLES[:5]),
    ("Out of scope, refused before the model runs", EXAMPLES[5:7]),
    ("Known failure cases from the error analysis", EXAMPLES[7:]),
]


def ui_assets():
    """theme, css and head for launch(): the Data Pixel Arc + Aurora backdrop and the dark glass skin."""
    import gradio as gr

    def read(name):
        with open(os.path.join(UI_DIR, name), encoding="utf-8") as f:
            return f.read()

    head = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600'
            '&family=Geist+Mono:wght@400;500&family=Instrument+Serif&display=swap">'
            f"<script>{read('data_pixel_arc.js')}</script><script>{read('backdrop.js')}</script>")
    theme = gr.themes.Base(primary_hue="emerald", neutral_hue="zinc",
                           font=[gr.themes.Font(n) for n in ("Geist", "Inter", "system-ui", "sans-serif")],
                           font_mono=[gr.themes.Font(n) for n in ("Geist Mono", "Consolas", "monospace")])
    dark = dict(body_background_fill="#030308", body_text_color="#eef2ef", body_text_color_subdued="#7c8882",
                background_fill_primary="transparent", background_fill_secondary="rgba(255,255,255,0.03)",
                block_background_fill="transparent", block_border_color="rgba(255,255,255,0.08)",
                block_label_text_color="#7c8882", block_title_text_color="#7c8882",
                border_color_primary="rgba(255,255,255,0.1)", input_background_fill="rgba(255,255,255,0.04)",
                color_accent="#34d399", color_accent_soft="rgba(52,211,153,0.15)")
    import inspect
    allowed = set(inspect.signature(theme.set).parameters)
    both = {**dark, **{k + "_dark": v for k, v in dark.items()}}
    theme = theme.set(**{k: v for k, v in both.items() if k in allowed})
    return dict(theme=theme, css=read("theme.css"), head=head)


def esc(x):
    import html
    return html.escape(str(x), quote=True)


def render(res, label, note, adapter, seconds):
    """One answer as an HTML card: verdict, answer, conditions, citations, guardrail note and NLI claim check."""
    conf = res["confidence"]
    kind = VERDICT_CLASS.get(res["eligibility"], "insufficient")
    out = [f'<article class="ds-card {"ds-card--adapter" if adapter else "ds-card--base"}">',
           f'<div class="ds-card__head"><span class="ds-card__model">{esc(label)}</span>'
           f'<span class="ds-card__note">{esc(note)}</span><span class="ds-card__time">{seconds:.1f} s</span></div>',
           f'<div class="ds-verdict ds-verdict--{kind}">{esc(res["eligibility"])}</div>',
           f'<p class="ds-answer">{esc(res["answer"])}</p>']
    if res.get("conditions"):
        out.append('<div class="ds-field"><span class="ds-field__label">Conditions</span><ul>'
                   + "".join(f"<li>{esc(c)}</li>" for c in res["conditions"]) + "</ul></div>")
    if res.get("citations"):
        out.append('<div class="ds-field"><span class="ds-field__label">Cited clauses</span>'
                   + "".join(f'<span class="ds-chip">{esc(c)}</span>' for c in res["citations"]) + "</div>")
    if res.get("hallucinated_citations"):
        out.append('<div class="ds-field"><span class="ds-field__label">Invented citations, removed</span>'
                   + "".join(f'<span class="ds-chip ds-chip--struck">{esc(c)}</span>'
                             for c in res["hallucinated_citations"]) + "</div>")
    reason = res.get("guardrail")
    if reason == "low_similarity":
        out.append(f'<div class="ds-guard">Refused before the model ran: the best match scored {conf:.2f}, '
                   f'below the {THRESHOLD} threshold.</div>')
    elif reason == "format_error":
        out.append('<div class="ds-guard">The model did not return valid JSON, so the safe fallback answer '
                   'was shown instead.</div>')
    v = res.get("verification") or {}
    if v.get("claims"):
        ok = sum(c["supported"] for c in v["claims"])
        out.append(f'<div class="ds-field"><span class="ds-field__label">Claim check (NLI): {ok} of '
                   f'{len(v["claims"])} supported by the cited text</span><ul class="ds-claims">')
        for c in v["claims"]:
            mark = '<span class="ok">&#10003;</span>' if c["supported"] else '<span class="bad">&#10005;</span>'
            out.append(f'<li>{mark}<span>{esc(c["claim"])}</span>'
                       f'<span class="score">{c["entailment"]:.2f}</span></li>')
        out.append("</ul></div>")
    out.append(f'<div class="ds-card__foot">schema valid: {"yes" if res.get("schema_ok") else "no"}</div></article>')
    return "".join(out)


def render_gate(conf):
    passes = conf >= THRESHOLD
    pct = max(0.0, min(1.0, conf)) * 100
    verdict = "passes, so the model answers" if passes else "is below the threshold, so the assistant refuses"
    return (f'<div class="ds-gate {"ds-gate--pass" if passes else "ds-gate--refuse"}">'
            f'<div class="ds-gate__text">Best match similarity <b>{conf:.2f}</b> against a threshold of '
            f'<b>{THRESHOLD}</b>: <span class="ds-gate__verdict">{verdict}.</span></div>'
            f'<div class="ds-gate__meter"><span class="ds-gate__fill" style="width:{pct:.1f}%"></span>'
            f'<span class="ds-gate__tick" style="left:calc({THRESHOLD * 100:.0f}% - 1px)"></span></div>'
            f'<div class="ds-gate__scale"><span>0.0</span><span>threshold {THRESHOLD}</span><span>1.0</span></div></div>')


def render_chunks(hits):
    rows = []
    for h in hits:
        text = h["text"][:260] + ("…" if len(h["text"]) > 260 else "")
        rows.append(f'<div class="ds-chunk"><span class="ds-chunk__rank">{h["rank"]}</span><div>'
                    f'<div class="ds-chunk__meta"><span class="ds-chunk__id">{esc(h["chunk_id"])}</span>'
                    f'<span class="ds-chunk__sim">cosine {h["dense_sim"]:.3f}</span>'
                    f'<span class="ds-chunk__section">{esc(h["section"][:70])}</span></div>'
                    f'<p class="ds-chunk__text">{esc(text)}</p></div></div>')
    return '<div class="ds-chunks">' + "".join(rows) + "</div>"


EMPTY = '<div class="ds-empty">Pick a demo question or type your own, then press Ask.</div>'

HERO = f"""
<section class="ds-hero">
  <p class="ds-hero__course">DS462 Generative AI, Track 2: legal and policy compliance</p>
  <h1>Every answer comes with the clause it stands on.</h1>
  <p class="ds-hero__lede">Ask about refunds, returns, warranties or privacy. The assistant searches 17 public
  policies, answers Yes, No or Conditional, cites the clause, and refuses when no policy covers the question.</p>
  <ul class="ds-facts">
    <li><b>671</b> policy clauses indexed</li>
    <li>Hybrid BM25 + dense retrieval</li>
    <li>Qwen2.5-1.5B with a <b>QLoRA r = 8</b> adapter</li>
    <li>Refuses below <b>{THRESHOLD}</b> similarity</li>
  </ul>
</section>"""

FOOT = ("""<div class="ds-foot"><b>Muhammad Umar Farooq, Maham Imran, Rafay Mirza</b>, GIK Institute. """
        """Informational only, not legal advice.</div>""")


def build_ui(rag, retriever):
    import gradio as gr

    configs = {"QLoRA r8 + RAG": [("QLoRA r8 + RAG", "deployed", "r8")],
               "Base + RAG": [("Base + RAG", "adapter off", False)],
               "Compare both": [("Base + RAG", "adapter off", False), ("QLoRA r8 + RAG", "deployed", "r8")]}

    def run(question, mode):
        question = (question or "").strip()
        if not question:
            return ('<div class="ds-empty">Type a question first.</div>', EMPTY, gr.update(visible=False), "", "")
        hits, conf = retriever.search(question, k=TOP_K, mode="hybrid")
        cards, raws = [], {}
        for label, note, adapter in configs[mode]:
            t = time.time()
            res = rag.answer(question, use_adapter=adapter)
            cards.append(render(res, label, note, adapter, time.time() - t))
            raws[label] = res.get("raw") or "(no model call: refused by the threshold)"
        raw_txt = "\n\n".join(f"--- {k} ---\n{v}" for k, v in raws.items())
        second = gr.update(value=cards[1], visible=True) if len(cards) > 1 else gr.update(value="", visible=False)
        return render_gate(conf), cards[0], second, render_chunks(hits), raw_txt

    with gr.Blocks(title="Policy Compliance Assistant | DS462") as demo:
        gr.HTML(HERO, padding=False)
        with gr.Column(elem_classes="ds-glass"):
            q = gr.Textbox(label="Your question", lines=2, elem_classes="ds-question",
                           placeholder="Can I return an opened item on Daraz?")
            with gr.Row(equal_height=True):
                mode = gr.Radio(list(configs), value="QLoRA r8 + RAG", label="Model", scale=3,
                                elem_classes="ds-mode")
                btn = gr.Button("Ask", variant="primary", scale=1, elem_classes="ds-ask")
            for title, items in EXAMPLE_GROUPS:
                gr.HTML(f'<p class="ds-group-label">{esc(title)}</p>', padding=False)
                with gr.Row(elem_classes="ds-chips"):
                    for text in items:
                        chip = gr.Button(text, size="sm", variant="secondary", elem_classes="ds-chip-btn",
                                         scale=0, min_width=0)
                        chip.click(None, None, q, js=f"() => {json.dumps(text)}")   # fills instantly, in the browser
        status = gr.HTML(elem_classes="ds-status", padding=False)
        with gr.Row(elem_classes="ds-answers", equal_height=True):
            answer_a = gr.HTML(EMPTY, padding=False)
            answer_b = gr.HTML(visible=False, padding=False)
        with gr.Accordion("Retrieved clauses (top 4, BM25 + dense fused with RRF)", open=True,
                          elem_classes="ds-acc"):
            chunks_out = gr.HTML('<div class="ds-empty">The four retrieved clauses appear here.</div>',
                                 padding=False, elem_classes="ds-chunks-out")
        with gr.Accordion("Raw model output (JSON)", open=False, elem_classes="ds-acc"):
            raw = gr.Code(language="json")
        gr.HTML(FOOT, padding=False)
        outs = [status, answer_a, answer_b, chunks_out, raw]
        btn.click(run, [q, mode], outs)
        q.submit(run, [q, mode], outs)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="run the LLM on CPU")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter folder (default: rank_r8)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    rag_sys, retr = load_system(a.cpu, a.adapter)
    print(f"UI theme {UI_VERSION} loaded from {UI_DIR}")
    print("\nReady. Opening http://127.0.0.1:%d in your browser..." % a.port)
    build_ui(rag_sys, retr).launch(server_port=a.port, inbrowser=True, **ui_assets())
