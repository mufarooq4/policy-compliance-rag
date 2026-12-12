# Version history: what each data-cleaning change did

All three versions are scored on the same manually reviewed benchmark (29 in-scope + 10 out-of-scope questions).
Best adapter of each version shown. One in-scope question = 3.4 percentage points, so gaps of one or two
questions are within noise.

| Metric | v2 (r4) | v3 (r16_attn) | **v4 (r8, final)** |
|---|---|---|---|
| Eligibility accuracy (in-scope) | 58.6 % | 48.3 % | **55.2 %** |
| Missed policy exceptions (of Conditional) | 71.4 % | **14.3 %** | 57.1 % |
| Citation hit rate (gold clause cited) | 69.0 % | 62.1 % | **72.4 %** |
| Exact clause citation precision | 74.1 % | 72.0 % | **80.8 %** |
| Hallucinated citation rate | **0.0 %** | 3.7 % | **0.0 %** |
| False refusal rate | **6.9 %** | 10.3 % | 10.3 % |
| LLM-judge faithfulness (1-5) | 4.77 | 4.69 | **4.85** |

## What changed and why
- **v2:** many training targets said "Yes, if …" but were labelled **Yes**, so the model almost never answered
  Conditional (71 % of exceptions missed).
- **v3:** every "Yes, if X" target was relabelled **Conditional**. Missed exceptions fell to 14 %, but the model
  over-corrected: 11 of 19 plain-Yes questions were answered Conditional, even when the question already stated
  the condition was met ("I have the receipt").
- **v4 (submitted):** a condition the question already states as met is treated as settled, so the label is Yes.
  Conditional upsampling was removed. The result is the most balanced model: best citations, no hallucinated
  citations, and accuracy within one question of v2.

## Open limitation
Conditional answers are still the hardest class: 3 of 7 are recovered by v4. The NLI grounding gate removed
about 400 of 700 teacher answers in both v3 and v4, which shrank the training set; a larger NLI model or a
higher-quality teacher is the obvious next step.
