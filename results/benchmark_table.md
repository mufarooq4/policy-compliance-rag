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