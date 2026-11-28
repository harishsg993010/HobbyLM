# HobbyLM paper: changes to the HobbyLM-1B parts

**For:** Harish
**From:** Hariharan and Prabhurajhan
**Reviewed:** `hobbylm_2.pdf` (built Oct 24, 19:35), HobbyLM-1B parts only
**Date:** Oct 25, 2026

Thanks for the last round of fixes. Most of our earlier list is done (see the end of this file). Please make changes 1–6 before posting; they come from checking the paper against our own model card. 7–9 should go in too. The rest can wait for v2.

---

## Must fix before posting

### 1. Replace the 47.61 scores with the release evaluation

**Why:** our base model card deliberately leaves out the 7-task average 47.61 because no saved result file backs it. The paper also says the 1B was evaluated with "lm-eval 0.4.13, fp32, all examples". Those are the settings of our *release* evaluation, which gave different scores.

**Where:** Abstract, Figure 1, Table 16, Section 6.3, Appendix D.

**Abstract.** Find:
> HobbyLM-1B reaches a 47.6 average on seven zero-shot benchmarks.

Replace with:
> HobbyLM-1B reaches a 47.5 average on seven zero-shot benchmarks.

**Figure 1.** Move the HobbyLM-1B point from 47.61 to **47.54**. The caption stays as it is.

**Table 16, final column.** Replace with these values (± is the lm-eval standard error):

| Task | Metric | Final (step 95,367) |
|---|---|---:|
| HellaSwag | acc_norm | 43.66 ± 0.49 |
| PIQA | acc_norm | 67.85 ± 1.09 |
| WinoGrande | acc | 52.41 ± 1.40 |
| ARC-Easy | acc_norm | 54.76 ± 1.02 |
| OpenBookQA | acc_norm | 35.00 ± 2.14 |
| ARC-Challenge | acc_norm | 29.27 ± 1.33 |
| BoolQ | acc | 49.82 ± 0.87 |
| **Average** | | **47.54** |

**Add a note under Table 16:**
> One BoolQ document (id 3154) exceeds the base model's 1,024-token context and was left-truncated; without it, BoolQ is 49.83. Standard errors and run details are in the base model card.

**The "Before anneal" column (44.71)** has no saved result file either. Pick one:

- **Option A (preferred).** We re-run the saved pre-anneal checkpoint (`base-pretrain-step81000`) with the same lm-eval 0.4.13 setup. This costs about $3 and we'll send the numbers.
  - Then relabel the column "Before anneal (step 81,000)".
  - Recompute the Change column.
  - Update the Section 6.3 sentence "The anneal raised the average by 2.90 points and improved six of seven tasks. BoolQ fell 6.70 points."
- **Option B (if we can't wait).** Remove the "Before anneal" and "Change" columns, so Table 16 shows the final model only.
  - In Section 6.3, delete: "The anneal raised the average by 2.90 points and improved six of seven tasks. BoolQ fell 6.70 points."
  - In Section 6.4, "What the anneal changed", find:
    > Over the anneal steps, validation loss on FineWeb rose from 3.41 to 3.55 while benchmark accuracy improved.

    Replace with:
    > Over the anneal steps, validation loss on FineWeb rose from 3.41 to 3.55.
  - Delete the BoolQ hypothesis sentences, from "The team's hypothesis for the BoolQ drop…" to "…This hypothesis has not been tested."
  - Keep the sentences explaining that the anneal data moved the model away from web text.

### 2. Delete the function-calling probes paragraph (Section 6.4)

**Why:** our model card leaves out "the function-calling elicitation pass@k numbers" because no saved result backs them.

**Delete the whole paragraph** starting:
> Function-calling probes. HobbyLM-1B was not trained on tool-use data…

and ending:
> …The team suspects the code portion of the data contributes.

### 3. Training time: 68 h vs 76 h

**Why:** the paper says about 68 h and about 272 GPU-hours, calculated as 95,367 steps × 2.57 s. Our model card and the GitHub README say "about 76 hours". They must agree. We'll check the WandB run times tonight and tell you which applies.

**Where:** Section 6.2 ("Compute") and Appendix C, Table 23 (the HobbyLM-1B row).

- **If WandB shows about 68 h:** no change to the paper. We'll fix the model card and README.
- **If WandB shows about 76 h:** change Section 6.2 to
  > The full schedule took about 76 h of wall-clock time on four GPUs (about 304 GPU-hours), including [we'll send the reason, e.g. restarts and the main-to-anneal handoff].

  and change the Table 23 row to `≈76 h | ≈304`.

### 4. Credit Jarvis Labs

**Add before the References:**
> **Acknowledgments.** We thank Jarvis Labs for $478 in GPU credits toward the HobbyLM-1B training run.

(Add your own acknowledgments to the same section if you have any.)

**Table 14, Hardware row.** Find:
> 4× NVIDIA H200 SXM, one node

Replace with:
> 4× NVIDIA H200 SXM, one node (Jarvis Labs)

### 5. Limitations: context length

**Section 8, "1B comparability" bullet.** Find:
> The 1B context length is 1,024 tokens.

Replace with:
> HobbyLM-1B base has a 1,024-token context. HobbyLM-1B-Instruct is configured for 4,096 tokens, but long-context retrieval is unverified, and its parent checkpoint failed a 4K retrieval test.

### 6. Expand the Instruct paragraph into a short subsection

**Where:** Section 6. Replace the paragraph "Instruction-tuned variant. Hariharan and Prabhurajhan also fine-tuned…" with a new subsection after 6.4:

> **6.5 HobbyLM-1B-Instruct**
>
> Hariharan M. S. and Prabhurajhan R. also fine-tuned the base model into HobbyLM-1B-Instruct, which follows simple instructions, rewrites and extracts text, and makes single function calls in a Python-list format. The lineage is: base → 2K context extension → 4K stage → Broad-Instruct SFT, step 3,450. The released weights are identical to the raw step-3,450 checkpoint (280 of 280 tensors match). SFT used sequence length 4,096 on [**we'll fill in: data mix and size**] for [**we'll fill in: steps, learning rate**]. It is released with GGUF (Q4_K_M, Q8_0, F32) and MLX builds (Appendix A).
>
> Table X compares the two models under the same evaluation (lm-eval 0.4.13, fp32, 0-shot, all examples). Changes are observed differences only; we ran no significance test. CommonsenseQA and MMLU are at chance level for both models (20% and 25%).

**New Table X: HobbyLM-1B base vs Instruct, 0-shot.**

| Benchmark | Metric | Base | Instruct |
|---|---|---:|---:|
| HellaSwag | acc_norm | 43.66 | 46.64 |
| ARC-Easy | acc_norm | 54.76 | 54.12 |
| ARC-Challenge | acc_norm | 29.27 | 28.41 |
| PIQA | acc_norm | 67.85 | 68.88 |
| WinoGrande | acc | 52.41 | 50.75 |
| OpenBookQA | acc_norm | 35.00 | 36.20 |
| BoolQ | acc | 49.82 | 53.36 |
| *7-task average* | | *47.54* | *48.34* |
| SIQA | acc | 40.89 | 40.33 |
| CommonsenseQA | acc | 19.98 | 18.18 |
| SciQ | acc / acc_norm | 82.90 / 75.80 | 82.70 / 77.10 |
| MMLU (0-shot) | acc | 25.31 | 24.78 |

**IFEval (Instruct only)**, one sentence after the table:
> On IFEval (all 541 prompts, official lm-eval 0.4.13 scoring, the model's chat template, greedy decoding, a 2,048-token response budget), HobbyLM-1B-Instruct scores 22.92 prompt-level strict, 37.77 instruction-level strict, 24.95 prompt-level loose and 40.53 instruction-level loose. 135 of 541 responses hit the 2,048-token limit, and 2 prompts overlap the instruction-tuning mix.

**Don't cite the BFCL scores** (simple 59, multiple 56, irrelevance 2.5). They come from a different checkpoint.

---

## Should fix

### 7. Computer Use v0.1 for the 1B

Prabhurajhan's Mac computer-use adapter is public (`Hobbylm/hobbylm-1B-computer-use`) but isn't in the paper. Pick one:

- **Add it.** One sentence at the end of 6.5:
  > Prabhurajhan R. also trained HobbyLM-1B Computer Use v0.1, a LoRA adapter for HobbyLM-1B-Instruct that turns plain-English requests into Mac actions offline. It is released with its app, harness and evaluation suite (Appendix A); we do not evaluate it in this paper.

  Then:
  - Table 1: add the row `HobbyLM-1B Computer Use v0.1 | Mac computer-use LoRA | Prabhurajhan R.`
  - Appendix F: add "Prabhurajhan R. built HobbyLM-1B Computer Use v0.1."
  - Appendix A: add the row in item 8.
- **Or leave it out** and add to Section 6:
  > Other adapters built on HobbyLM-1B are outside the scope of this paper.

Either way, the 500M model is called "HobbyLM-Computer-Use" (Table 10, Appendix A), so always call ours "HobbyLM-1B Computer Use v0.1" to keep them apart.

### 8. Appendix A, Table 19: add rows

| Artifact | Location | Description |
|---|---|---|
| HobbyLM-1B chat | spaces/harims95/hobbylm-1b-chat | interactive demo |
| HobbyLM-1B Computer Use v0.1 *(only if 7 = add)* | Hobbylm/hobbylm-1B-computer-use | LoRA adapter for HobbyLM-1B-Instruct, Mac actions |

Also change the description of the existing **HobbyLM-1B GGUF** row to:
> Instruct in Q4_K_M, Q8_0 and F32; base in F32. Needs the patched llama.cpp from the v1.0.0 release; stock Ollama does not load these files.

Don't add a checkpoints repository; it isn't public.

### 9. Say the 1B training code is private

**Section 6, first paragraph.** Find:
> HobbyLM-1B was built in a separate code base (revision 86dbb90).

Replace with:
> HobbyLM-1B was built in a separate, private code base (revision 86dbb90).

**Limitations, "1B comparability" bullet.** Add:
> The HobbyLM-1B training and data-preparation code is not public.

(We'll tell you separately if we want to add "available from the authors on request".)

---

## Optional (fine for v2)

10. **Section 6.4, data order at 130M.** The gap is 0.37 points from single runs, so soften the claim. Find:
    > With stratified ordering, the same data and model beat the baseline with half the tokens.

    Replace with:
    > With stratified ordering, the same data and model matched the baseline (43.34 vs 42.97, single runs) with half the tokens.
11. **Section 6.1, Tokenizer.** "On samples of the mixture" → "On a ~200 MB sample of the mixture".
12. **Section 6.1, codeparrot bullet.** "gated for the team's access token" → "gated for the team's access token at the time".
13. **Later:** running two reference models (e.g. SmolLM2-360M and Pythia-410M) through our lm-eval 0.4.13 setup would show how much the two harnesses differ, and would let us remove "same-harness baselines pending" from Limitations.

---

## Already fixed in hobbylm_2.pdf (no action)

"Serverless or on-demand", 2.49 s, FineMath-4plus, the SmolLM-Corpus citation, the Table 17 caption, the Figure 1 caption, the open-artifacts sentence, the evaluation version and metric line, the Instruct row in Table 1, the Instruct line in Appendix F, and the new Hugging Face and GitHub links (all checked live and public).

---

## Our own to-do list (Hariharan and Prabhurajhan, not for Harish)

- [ ] WandB run times for the main and anneal runs → tell Harish 68 h or 76 h (item 3).
- [ ] Re-run the pre-anneal eval on `base-pretrain-step81000` with the same setup, or tell Harish to use Option B (item 1).
- [ ] Send the SFT data mix, steps and learning rate for 6.5 (item 6).
- [ ] Decide on item 7 (add Computer Use v0.1 or leave it out).
- [ ] Find the saved files behind these numbers before v2:
  - router precision (62%, 97.6% → 61%)
  - the 130M score of 43.34
  - the $1,167 billing figure (Jarvis invoice)
- [ ] Name style: Harish uses his full name, we use initials. Decide, and type our names into the arXiv form exactly as they appear in the PDF.
- [ ] Fix our docs after the paper:
  - GitHub README says the curated mix "beat raw FineWeb at equal tokens"; it should say half the tokens (5B vs 10B).
  - Make the hours match item 3.
  - The base model card shows BFCL scores from a different checkpoint; label them.
