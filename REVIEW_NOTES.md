# Manual review of the evaluation data (v2 run)

Reviewed by checking every item against its gold policy clause. **Team: skim the tables below (about 10 minutes) and change anything you disagree with in the two CSV files.**

## Benchmark (`data/eval_benchmark_reviewed.csv`)

- Before: 35 in-scope (26 Yes / 8 Conditional / 1 No) + 10 out-of-scope
- After: **29 in-scope (19 Yes / 7 Conditional / 3 No) + 10 out-of-scope = 39 questions** (the handout asks for 30-50)
- All 10 out-of-scope questions were checked: none is answerable from the corpus.
- Labelling rule used: **Conditional** only when the answer depends on a fact the question does not settle; if the user's situation already meets (or fails) the condition, the label is Yes (or No).

| QID | Action | Old | New | Reason |
|---|---|---|---|---|
| Q001 | edited | Conditional | Conditional | Added the second condition from the clause (no transferred items). |
| Q002 | relabelled | No | Conditional | Was 'No'; the clause allows defective non-returnable items to be reported within 7 days. |
| Q006 | relabelled | Conditional | No | Was 'Conditional'; the user already played a game this cycle, so the condition fails. |
| Q008 | dropped | Conditional |  | Question asks whether GPC blocks cookies; the clause only says GPC stops data sharing. No answerable label. |
| Q009 | dropped | Yes |  | Clause covers indirect-loss exclusions, not power-outage damage; the question is not answerable from the passage. |
| Q012 | dropped | Conditional |  | Question is incoherent (being 'listed as a representative'); the clause is about what data GitHub receives. |
| Q013 | relabelled | Yes | No | Was 'Yes'; the clause says the licence ends on termination. |
| Q016 | dropped | Conditional |  | Clause is ambiguous for this situation and the gold answer contradicts it. |
| Q017 | dropped | Yes |  | Sharing on Facebook needs a click, which does send data; the 'Yes' depends on reading, not on the policy. |
| Q018 | dropped | Yes |  | The 14-day full-refund detail is on another page; the chunk only says a statutory right exists. |
| Q019 | relabelled | Yes | Conditional | Was 'Yes' with an 'as long as' answer; the return-period condition is still open. |
| Q020 | relabelled | Yes | Conditional | Was 'Yes'; the clause gives a refund only for a failure of substantial character. |
| Q029 | edited | Yes | Yes | Kept 'Yes' (free sharing already meets the condition); reworded the gold answer. |
| Q031 | edited | Yes | Yes | Gold answer was a sentence fragment; rewritten. |
| Q033 | edited | Yes | Yes | Gold answer misattributed the DoubleClick control; rewritten. |
| Q035 | relabelled | Yes | No | Was 'Yes'; risk passes on physical possession. |

## SFT validation split (`data/sft_val_reviewed.csv`, column `keep`)

- Kept **27 / 60**. Each rejected row has a `review_note`.
- 18 rejected for **label inconsistency**: the target answer says "Yes, if ..." but is labelled Yes with no conditions. This is the main reason the fine-tuned models under-use the Conditional label (missed exceptions 71-86%): the training targets taught "Yes, if" = Yes.
- 15 rejected for **unsupported or invented content** (e.g. invented durations, '24 hours' instead of 'promptly', hallucinated vendor lists).
- The adapters were already trained on these targets; the review is reported as a finding (teacher-label noise) and as the first fix for future work: apply the Conditional rule to the answer text, not only to the conditions list.

## Effect on results (`results/benchmark_table_reviewed.md` / `.tex`)

- Eligibility accuracy after review: Base + RAG 6.9%, **QLoRA r4 58.6%**, r8 55.2%, r16 55.2%, r16 attention-only 48.3%.
- Before review, r16 ranked first (57.1%); after review, r4 does. The gaps are 1 question (3.4 points on 29 items), so rank differences are within noise. Validation loss agrees (0.167-0.170 for all ranks).
- BERTScore and the efficiency rows are copied from the full run (not recomputed on the reviewed subset); all other rows are recomputed.
---

## Review of the v4 training validation split (34 items)

The handout requires a manual check of the validation split of the synthetic instruction data. Every one of the 34
v4 validation targets was compared with the policy clauses it cites. Item-level decisions are in
`data/sft_val_reviewed.csv` (columns `review_action`, `review_note`, plus the corrected target).

| Outcome | Items |
|---|---|
| Correct as generated | 22 (18 in-scope, 4 out-of-scope) |
| Kept after a fix (2 relabelled, 2 edited) | 4 |
| Dropped as wrong | 8 |

So 26 of 34 targets (76 %) are usable after review. In-scope targets were correct as generated in 18 of 30 cases.

**Error types found**
- *Condition already met in the question* (V00, V21): "defective" vs "damaged", "Germany" vs "EEA". The v4 rule
  catches literal overlap only, so paraphrased conditions slip through.
- *Missing scope condition* (V23): a California-only right answered as an unconditional Yes.
- *Retrieval miss in the training context* (V20, V27): answered "Insufficient evidence" for questions the corpus
  does answer.
- *Unsupported or off-topic answers* (V04, V24, V28, V32, V33), three of them in the deliberate "gold chunk
  removed" items, where the teacher should have refused instead of improvising.
- *Teacher artefacts* (V15, V24): stray characters or the teacher's own commentary inside the question.

**Effect on the results.** The review was done after training, so the v4 adapters were trained and validated on
the unreviewed data; the reported validation loss uses the original 34 items. Extrapolating the 24 % error rate to
the 309 training targets suggests roughly 70 noisy examples, which is the most likely reason Conditional answers
remain the weakest class. The evaluation benchmark itself was reviewed separately (above) and is not affected.
