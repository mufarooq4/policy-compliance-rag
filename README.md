# Legal & Policy Compliance Assistant (DS462, Track 2)

End-to-end GenAI system: from-scratch Transformers (Phase 1), grounded hybrid RAG with citation enforcement and
guardrails (Phase 2), and a QLoRA rank study on Qwen/Qwen2.5-1.5B-Instruct (Phase 3).

## Layout
- `phase1_transformers/`: tokenizer, attention/masks/blocks, encoder / decoder / encoder-decoder models, training loop, saved weights
- `phase2_rag/`: ingestion + section-aware chunking, dense+BM25 hybrid retriever (RRF), grounded JSON generation, guardrails, NLI claim verification, metrics
- `phase3_peft/`: `train_qlora.py` (one rank per run), `benchmark.py` (rank analysis, multi-config benchmark, LaTeX tables), adapters `rank_*/adapter`
- `common/`: teacher-LLM data pipelines and utilities
- `data/` · `figures/` · `results/` (`benchmark_table.tex`, `rank_ablation.tex` are ready for the IEEE report)

## Trained adapters and report
- The four LoRA adapters (`rank_r4`, `rank_r8`, `rank_r16`, `rank_r16_attn`; 17-74 MB each) are too large for the repository.
  Download the project zip attached to release **v1.0** on this repository's **Releases** page; it contains the complete project with
  `phase3_peft/rank_*/adapter/adapter_model.safetensors`. The deployed adapter is `rank_r8`.
  The adapter configs and training logs are kept here in `phase3_peft/rank_*/`.
- The raw policy pages (`data/raw_docs/`) are not committed; the notebook downloads them again from their public URLs.
  The parsed text is in `data/documents.json` and the chunks in `data/chunks.json`.
- IEEE report: `docs/DS462_Project_Report.pdf`.

## Reproduce
Run `ds462_policy_assistant.ipynb` (included, with outputs) on Kaggle (GPU T4 x2, internet on), or train one rank:
`CUDA_VISIBLE_DEVICES=0 python phase3_peft/train_qlora.py --r 8 --alpha 16 --target attn_mlp --train data/sft_train.jsonl --val data/sft_val.jsonl --out phase3_peft/rank_r8`

## Live demo
`python demo_app.py` (from this folder) starts a local Gradio app: hybrid RAG + the r8 QLoRA adapter on a 4-bit Qwen2.5-1.5B, with a switch to compare against the base model. It needs about 2 GB of GPU memory (or `--cpu`). The page styling (animated pixel-horizon and aurora background, glass panels) lives in `demo_ui/`; keep that folder next to `demo_app.py`. Before the first run, copy `phase3_peft/rank_r8/adapter/adapter_model.safetensors` from the v1.0 release zip into the same path here; the repository holds the adapter config but not its weights.

## Corpus
17 policy documents, 671 chunks (220 words, 40 overlap). Similarity threshold 0.71 (tuned on a dev split).

## Phase 1
Intent classifier: accuracy 0.879, macro-F1 0.866; decoder LM validation perplexity 166.0.

## Retrieval ablation
| retriever   |   Recall@1 |   Recall@3 |   Recall@5 |   Recall@10 |   MRR |
|:------------|-----------:|-----------:|-----------:|------------:|------:|
| dense       |      0.655 |      0.828 |      0.897 |       0.931 | 0.741 |
| bm25        |      0.69  |      0.828 |      0.862 |       0.931 | 0.766 |
| hybrid      |      0.793 |      0.897 |      0.931 |       1     | 0.856 |

## LoRA rank ablation
| run      |   r |   alpha |   alpha/r | targets   |   trainable params (M) |   trainable % |   adapter (MB) |   peak train VRAM (MB) |   time / epoch (min) |   final train loss |   best val loss |   final val loss |   analytical params (M) |
|:---------|----:|--------:|----------:|:----------|-----------------------:|--------------:|---------------:|-----------------------:|---------------------:|-------------------:|----------------:|-----------------:|------------------------:|
| r16_attn |  16 |      32 |         2 | attn      |                  4.358 |         0.282 |         16.653 |                2113.85 |                9.117 |              0.204 |           0.138 |            0.138 |                   4.358 |
| r4       |   4 |       8 |         2 | attn_mlp  |                  4.616 |         0.298 |         17.658 |                2117.08 |               10.029 |              0.206 |           0.14  |            0.14  |                   4.616 |
| r8       |   8 |      16 |         2 | attn_mlp  |                  9.232 |         0.595 |         35.268 |                2161.61 |               10.543 |              0.18  |           0.137 |            0.137 |                   9.232 |
| r16      |  16 |      32 |         2 | attn_mlp  |                 18.465 |         1.182 |         70.487 |                2226.45 |                9.989 |              0.146 |           0.134 |            0.135 |                  18.465 |

## Benchmark (all configurations)
| Metric | Zero-shot (no RAG) | Base + RAG | QLoRA r4 + RAG | QLoRA r8 + RAG | QLoRA r16 + RAG | QLoRA r16_attn + RAG |
|---|---|---|---|---|---|---|
| **Retrieval** | | | | | | |
| Recall@1 (%) ↑ | -- | 79.3 | 79.3 | 79.3 | 79.3 | 79.3 |
| Recall@k (%) ↑ | -- | 93.1 | 93.1 | 93.1 | 93.1 | 93.1 |
| MRR ↑ | -- | 0.86 | 0.86 | 0.86 | 0.86 | 0.86 |
| **Generation & grounding** | | | | | | |
| JSON validity (LLM outputs) (%) ↑ | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Schema compliance (LLM outputs) (%) ↑ | 41.0 | 63.0 | **100.0** | **100.0** | **100.0** | **100.0** |
| Eligibility accuracy (in-scope) (%) ↑ | 3.4 | 20.7 | 44.8 | **55.2** | **55.2** | 51.7 |
| Exact clause citation precision (%) ↑ | -- | 56.9 | 80.0 | **80.8** | 80.0 | 80.0 |
| Citation hit rate (gold clause cited) (%) ↑ | 0.0 | 41.4 | 69.0 | **72.4** | 69.0 | 69.0 |
| Hallucinated citation rate (%) ↓ | **0.0** | 18.5 | **0.0** | **0.0** | 3.7 | **0.0** |
| Missed policy exceptions (of Conditional) (%) ↓ | 85.7 | 100.0 | 85.7 | **57.1** | **57.1** | 71.4 |
| Refusal accuracy (out-of-scope) (%) ↑ | 0.0 | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** |
| False refusal rate (in-scope) (%) ↓ | 89.7 | 51.7 | 13.8 | **10.3** | **10.3** | 13.8 |
| Faithfulness to gold clause (NLI) (%) ↑ | -- | **50.0** | 38.0 | 32.7 | 38.5 | 38.0 |
| Claim support ratio (NLI) (%) ↑ | -- | 43.8 | **50.0** | 44.2 | 48.0 | **50.0** |
| ROUGE-L F1 (in-scope answered) (%) ↑ | 7.9 | 33.2 | 40.6 | 41.4 | **42.4** | 39.8 |
| BERTScore F1 (in-scope answered) (%) ↑ | 84.3 | 91.2 | 91.4 | 91.6 | **91.9** | 91.4 |
| LLM-judge faithfulness (1-5) ↑ | -- | 4.69 | **4.85** | **4.85** | 4.77 | **4.85** |
| **Efficiency** | | | | | | |
| Latency mean (ms/query, bs=1) ↓ | **3,131** | 3,379 | 9,134 | 8,594 | 9,135 | 7,333 |
| Latency p95 (ms/query, bs=1) ↓ | **4,352** | 6,427 | 14,373 | 14,898 | 13,124 | 11,533 |
| Throughput (ms/query, bs=8) ↓ | **847** | 1,036 | 1,732 | 1,744 | 1,633 | 1,454 |
| Peak inference VRAM (MB) ↓ | **2,064** | 3,096 | 3,802 | 3,802 | 3,802 | 3,096 |
| Weights footprint (MB) ↓ | **1,070** | **1,070** | 1,088 | 1,105 | 1,140 | 1,087 |

## Human-in-the-loop review
The evaluation benchmark was generated by the teacher model and then checked item by item against the gold
clauses: 6 unanswerable items dropped, 6 relabelled, 4 gold answers rewritten. See `REVIEW_NOTES.md` and
`data/benchmark_review_log.csv`. The reviewed set ships as `common/eval_benchmark_reviewed.json`.
The validation split of the training data was also checked by hand (34 items: 22 correct, 4 fixed, 8 dropped);
see `data/sft_val_reviewed.csv` and the second part of `REVIEW_NOTES.md`.

## Version history
The training-data labelling rules were revised twice after error analysis (v2 → v3 → v4). The comparison is in
`results/version_history.md`. The submitted adapters and every number above are from v4; deployed adapter: **r8**.

References: Vaswani et al. 2017; Harvard NLP *The Annotated Transformer*; Karpathy *minGPT*; Hu et al. 2021 (LoRA); Dettmers et al. 2023 (QLoRA); Cormack et al. 2009 (RRF).
