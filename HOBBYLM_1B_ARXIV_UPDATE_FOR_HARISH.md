# HobbyLM-1B: proposed arXiv updates for Harish

**Prepared:** 25 October 2026  
**Scope:** Section 6.5 and related statements about the **HobbyLM-1B Broad-Instruct SFT step3450** checkpoint. These changes do not revise Harish's 130M/500M experiments or their results.

## Message to Harish

Please add the actual 1B SFT data and training lineage to Section 6.5 using the proposed text and appendix below. The latest saved-artifact investigation recovered the final checkpoint's metadata and identified prior training exposure in our internal Broad-95 evaluation set.

The important changes are:

1. The lineage includes the 100-step function-calling pilot between the 2K and 4K stages, followed by recovery SFT and subsequent continuations.
2. Step3450 represents 3,450 SFT optimizer steps along the selected branch, not 3,450 steps added after step2750. The earlier context-extension and calling-pilot steps are separate.
3. The SFT used multiple public and internally generated datasets, with different prompt formats across buckets.
4. Broad-95 is an exposed internal diagnostic set, not a held-out generalization benchmark.
5. Some execution details remain reconstructed or unknown; the paper should preserve those qualifications.

This handoff is based on Claude Code's latest investigation supplied by Hariharan. It is an editorial synthesis, **not an independent re-execution of the checkpoint or sampler audit**. The investigation's evidence should be archived permanently and checked by the 1B authors before final submission.

## 1. Proposed replacement for Section 6.5

### 6.5 HobbyLM-1B-Instruct

The released HobbyLM-1B Broad-Instruct checkpoint is not fine-tuned directly from the released 1,024-token base. Its lineage first extends the base to 2,048 tokens over 550 steps, then applies a 100-step function-calling pilot, followed by a 150-step extension to 4,096 tokens using plain RoPE (θ = 10⁴, without RoPE scaling). This 4K stage starts from the calling pilot's weights. The resulting R2 checkpoint failed its recorded 4K retrieval evaluation; training at a sequence length of 4,096 should therefore not be interpreted as demonstrated retrieval across that context length.

R2 initializes a four-stage SFT path: 500 recovery steps over 15 data buckets; 250 continuation steps over 18 buckets; 2,000 further steps over 19 buckets to checkpoint 2,750; and a final 700-step Broad-Instruct continuation over 19 buckets, four of which were rebuilt. The preceding continuation run also produced later checkpoints up to step4,750, but those checkpoints are not ancestors of the release. The SFT step counter begins at the recovery stage, so the selected branch contains 3,450 SFT optimizer steps, excluding the earlier extension and calling-pilot stages. Checkpoint metadata and the inspected trainer are consistent with restoration of optimizer state, token counters and sampler state between SFT stages, with selected buckets reinitialized during data migrations. The final-stage launch command and the exact trainer file executed remotely were not preserved.

Public SFT sources include SmolTalk subsets for dialogue, rewriting, constraints and summarization; Nemotron-SFT-Agentic-v2; and callable examples derived from Glaive function-calling v2, ToolACE and xLAM-60k. Other buckets contain internally constructed math, Python, grounded-answering, instruction-following, structured-output and tool-use examples. The upstream sources of the semantic-abstention reservoir remain incompletely traced. Appendix Table X lists the prepared final-stage datasets and configured sampling shares. These describe the training mixture, not the number of distinct examples consumed.

Training uses 4,096-token sequences and a configured batch of 256 sequences per optimizer step (micro-batch 8, gradient accumulation 32). The step3450 checkpoint records approximately 3.62 billion processed token positions and 78.1 million supervised tokens across the selected SFT path. These totals include padding or masked positions in the former and SFT plus replay supervision in the latter; they are not counts of unique training tokens. Pretraining-style replay is configured at approximately 0.46% of sampled rows, with an expected contribution of approximately 20% of supervised tokens. Its actual supervised-token share was not separately established.

In the inspected training implementation, SFT supervision covers the response, including its end-of-text token, while replay uses full-token supervision. With replay weight λ = 1, the chunked cross-entropy objective is normalized over the combined supervised tokens, with auxiliary and z-loss terms added separately. Prompt formats vary by bucket: inspected conversational and tool-use examples use textual role markers, whereas inspected rewriting, summarization and extraction examples use instruction-and-input formats without those markers. This checkpoint has no subsequent preference or safety tuning.

**Editorial note:** If space is tight, move the final two paragraphs' batch, token-counter and objective details into the appendix. Keep the actual data sources and lineage in the main text.

## 2. Appendix Table X — final-stage prepared data and configured sampling

**Suggested caption:** Prepared datasets and configured sampling shares for the final Broad-Instruct stage, step2750→3450. The SFT shares are conditional on selecting an SFT row and are rounded; replay is a separate approximately 0.46% share of all sampled rows. Dataset sizes are prepared row counts, not unique examples consumed. Earlier stages used different mixtures and, for some buckets, different files.

| SFT bucket | Source / provenance | Prepared rows in final stage | Configured SFT row share |
|---|---|---:|---:|
| Nemotron Policy-B | `nvidia/Nemotron-SFT-Agentic-v2`; revision of consumed file unknown | 130,411 | 22.6% |
| Verified math v2 | Internal generation | 159,852 | 11.6% |
| Math answer-key v1 | Internal generation | 120,000 | 8.7% |
| smol-magpie-ultra | `HuggingFaceTB/smoltalk`, recorded revision prefix `5feaf2fd` | 261,204 | 8.5% |
| Tool trajectory v1 | Internal generation | 30,000 | 7.5% |
| Python coding v2 | Internal generation | 89,998 | 6.0% |
| Multispan synthesis v2 | Internal generation | 89,986 | 5.4% |
| Semantic abstention | Upstream sources unresolved | 5,455 | 5.2% |
| Document knowledge v1 | Internal generation | 77,727 | 4.7% |
| Python coding v1 | Internal generation | 60,000 | 4.0% |
| Precise instruction v2 | Internal generation | 48,236 | 3.6% |
| Callable positives | Glaive / ToolACE / xLAM; recorded revision prefixes `e7f4b645` / `6bda777c` / `26d14ebf` | 17,994 | 3.1% |
| smol-rewrite | SmolTalk, `5feaf2fd` | 4,599 | 2.7% |
| Structured output v2 | Internal generation | 30,702 | 2.3% |
| Grounded summarization | SmolTalk smol-summarize, `5feaf2fd` | 2,143 | 1.5% |
| Short-context tool result | Internal generation | 1,978 | 1.3% |
| Tool-result natural answer | Internal generation | 654 | 0.5% |
| smol-constraints | SmolTalk, `5feaf2fd` | 5,400 | 0.4% |
| Grounded JSON extraction | smol-summarize emails with constructed targets | 528 | 0.45% |

**Required table notes:**

- Record full source repository names and full revision hashes in the accompanying provenance manifest where available. Do not silently infer missing revisions.
- Nemotron revision `7c804833` identifies a reserve pool in an earlier record; it has not been tied to the consumed file and must not be presented as that file's verified revision.
- Internal generators have recorded seed tags, but their exact code versions are not linked in the available investigation.
- The final stage rebuilt the magpie, rewriting, summarization and extraction buckets. Earlier magpie, rewriting and extraction counts were 261,254, 4,624 and 548, respectively.
- Replay uses pretraining-style shards; the actual file list and source revisions were not audited. Do not present a complete verified replay-source list.
- A configured sampling share is neither a measured supervised-token share nor a measure of learning contribution.

## 3. Appendix — lineage and training evidence

### Selected checkpoint path

| Stage | Output identity (SHA-256 prefix) | Steps on selected path |
|---|---|---:|
| Base | `947e80d9` | Base pretraining |
| 2K extension, `fourc_2048_retrieval/ckpt_550` | `0add7bf0` | 550 |
| Calling pilot, `ckpt_100` | `3f60c420` | 100 |
| 4K plain-RoPE R2, `ckpt_150` | `4a0c8215` | 150 |
| D: recovery SFT, step500 | `7f1e7213` | 500 |
| E: continuation, step750 | `df65ea5a` | 250 |
| F: selected continuation checkpoint, step2750 | `62bba97b` | 2,000 |
| G: Broad-Instruct release, step3450 | `ef62430d` | 700 |

The 800 extension/pilot steps precede the SFT step counter. Stage F's later step2751–4750 path and the separate step3400 summarization branch are not ancestors of step3450. Do not confuse stage label D here with the later RL-era model also called D.

### Supervised-token counters

| SFT stage | Supervised-token increment, SFT + replay |
|---|---:|
| D, 0→500 | 11,869,621 |
| E, 500→750 | 5,789,137 |
| F, 750→2750 | 43,678,658 |
| G, 2750→3450 | 16,776,587 |
| **Cumulative** | **78,114,003** |

The final raw-position counter is **3,617,587,200 = 3,450 × 1,048,576**. Counter increments should be described as checkpoint-recorded values, not an independent recount of the remote training stream.

### Optimizer and execution qualifications

- The investigation identifies Muon for matrix parameters and AdamW for the remaining parameters, with nominal peak rates of 8×10⁻⁴ and 1.2×10⁻⁵, respectively. AdamW β = (0.9, 0.95), weight decay 0.1.
- Stages D and E finish at approximately 0.1× the nominal rates; F and G finish at 0.5×. The verified final rates are Muon **4×10⁻⁴** and AdamW **6×10⁻⁶**.
- Equal learning rates at stages G's endpoints do **not** prove a constant rate throughout G. Its complete schedule and launch flags remain unknown.
- The inspected backward objective differs from the displayed logging formula. Describe the former as the inspected implementation; do not use the log's arithmetic as evidence of optimization weights.
- The remote trainer's runtime hash is missing. Code-history consistency supports a reconstruction, but does not establish byte-for-byte runtime identity.
- Some sampler coverage comes from a reconstructed step500 data-state bridge. Other buckets have unknown wrap counts. Do not label all per-bucket coverage as exact measured consumption.

## 4. Evaluation disclosure — important for the paper and model card

### Broad-95

**Broad-95 is not a held-out set.** The investigation reports the following earlier SFT exposure:

| Broad-95 component | Examples | Prior exposure reported |
|---|---:|---|
| Rewriting | 25 | All 25 source rows covered by a completed stage-F sampler pass; prompts and targets match |
| JSON extraction | 20 | All 20 source rows covered by a completed stage-F pass; prompts match, targets match for 9; the other 11 had a buggy recipient target |
| Dialogue recall | 25 | 7 source rows identified in earlier sampling records; some evidence depends on reconstructed state |
| Factual explanation | 25 | 3 source rows identified in earlier sampling records; some evidence depends on reconstructed state |

Thus **55/95 source examples have reported prior SFT sampling exposure**, with differing levels of exact prompt/target verification. This is not equivalent to 55 exact answer matches. The other 40 cannot be certified as globally unseen: the true earlier magpie token files, some near-duplicates, pretraining and replay were not fully checked.

**Paste-ready disclosure if Broad-95 is reported:**

> Broad-95 is an internal diagnostic set with confirmed prior SFT exposure. All rewriting and extraction source examples were covered by earlier training-bucket passes; additional dialogue and factual source examples were identified in sampling records. Removing these rows from the final-stage mixture did not undo their earlier exposure. We therefore do not interpret Broad-95 scores as held-out generalization. Changes between checkpoints are descriptive and do not isolate the effects of prompt formatting, mixture changes or additional training.

If Broad-95 is absent from the paper, it need not be introduced solely to report this finding. The disclosure still belongs wherever its scores are presented publicly, including the model card. Do not use it indirectly to substantiate a generalization claim elsewhere.

### Other evaluation sets

- **Reserved-150:** exclusions and overlap checks cover specific rewriting, extraction and summarization buckets. Other training sources are not fully checked. Avoid an unqualified global “held-out” claim.
- **FC-100:** the recorded exact-substring check covers three function-calling buckets. Broader or near-duplicate exposure remains unknown.
- **IFEval:** the reported two overlaps concern the **final-stage** instruction-tuning mixture; earlier stages and pretraining were not checked. Suggested wording: “Two prompts were flagged by the overlap check against the final-stage mixture; earlier stages were not checked.” Do not convert a similarity flag into a claim of proven consumption.
- **General-18 and lm-eval tasks:** this investigation did not establish a complete exposure audit. Unknown exposure is not proof of contamination and does not automatically invalidate those separate results.

## 5. Prompt-format correction

Replace any universal claim that the bundled chat template “reproduces the training format exactly” with:

> Training formats vary across data buckets. The bundled chat template follows the role-marker convention used in the inspected conversational and tool-use formats. Rewriting, summarization and JSON-extraction training examples used instruction-and-input formats without those markers. Format verification does not cover every bucket.

Likewise, scope the paper's `USER:` / `ASSISTANT:` examples to the model family they actually describe. Do not imply that Harish's 500M formats are the 1B SFT formats.

One reported inspected 1B tool-result example is:

```text
<|user|>
Convert 32.0 miles to kilometers.
<|assistant|>
[convert_length(value=32.0, from_unit='miles', to_unit='km')]
<|tool|>
{"value": 32.0, "from_unit": "miles", "to_unit": "km", "converted": 51.5}
<|assistant|>
That's roughly 51.5 km.<|endoftext|>
```

For this inspected example, only the final natural-language response and EOS are supervised. Earlier assistant/tool text is context. The role markers are ordinary tokenizer text, not dedicated special tokens. This example must not be generalized into a claim that every assistant turn in every bucket is supervised.

## 6. Related 1B result corrections already identified

These are separate from the new SFT data description, but should be resolved in the same paper revision:

- The saved release Run R reports a seven-task mean of **47.54 for base** and **48.34 for SFT**, with lm-eval 0.4.13. The historical 47.61 and base function-calling pass@k figures were explicitly withdrawn in the staged base card for missing original evidence. Recover that evidence before retaining them, or use the verified release results.
- Do not substitute the newer final score into an old before/after anneal table and retain the claimed gain. Both sides need a comparable documented protocol.
- Scope Appendix D's lm-eval 0.4.9.1 custom-wrapper description to the experiments that used it; the 1B release evaluation has a different recorded setup.
- The seven-prompt 1B GGUF spot check belongs to the SFT checkpoint. Identify that checkpoint explicitly rather than attributing its results to the base.

## 7. Evidence handoff for the authors — not manuscript text

The following paths are evidence locations on Hariharan's machine. Replace local paths with stable artifact links or archived manifests in the final paper.

Project root: `C:/Users/Asus/Desktop/130 mill/`

### Lineage and mixtures

- `.codex_tmp/gcs_backup/r2_lineage_bundle_20261005/LINEAGE.json`
- `.codex_tmp/gcs_backup/CONTEXT_EXTENSION_IDENTITY_20261005.md`
- `HOBBYLM_BROAD_SFT_V3_RECOVERY_MIXTURE_R2_500STEP_V1.json`
- `HOBBYLM_CONTINUATION_STEP500_MIXTURE_V2_18BUCKET.json`
- `HOBBYLM_BROAD_SFT_FULL_PLAN_V3_19BUCKET.json`
- `HOBBYLM_BROAD_INSTRUCT_SFT_V1_19BUCKET.json`
- `HOBBYLM_BROAD_INSTRUCT_SFT_V1_FROZEN.json`
- `HOBBYLM_BROAD_INSTRUCT_SFT_V1_SELECTION_RECORD.md`
- `HOBBYLM_BROAD_INSTRUCT_SFT_V1_FINAL_RESULTS.md`
- `HOBBYLM_BROAD_SFT_V3_STEP3750_4750_ROOT_CAUSE_REVIEW.md`

### Implementation and evaluation

- `training/train.py`: reported resume handling around lines 822–837; chunked objective around 1245–1295 and helper code around 135–178. Line numbers can change; archive the inspected revision.
- `hobbylm/data.py`: reported response/EOS masking around lines 320–372.
- `release_20261008_staging/eval_plan/RELEASE_EVAL_RESULTS.md`
- `release_20261008_staging/base/release/README.md`
- `release_20261008_staging/sft/release/README.md`
- `HOBBYLM_RESERVED_EVALUATION_SET_V1.json`
- `HOBBYLM_FC_HOLDOUT_V1.json`

### New investigation outputs — currently temporary

Reported directory:

```text
C:/Users/Asus/AppData/Local/Temp/claude/c--Users-Asus-Desktop-130-mill/767bbd49-3ad0-43a0-945d-527ce6fcb485/scratchpad/
```

Reported files: `exposure.json`, `near_dup.json`, `near_dup_reserved.json`, `consumption.json`, `ckpt3450_meta.json`, plus the scripts that produced them.

**Before submission:** preserve these outputs and scripts in a permanent evidence folder, record their hashes and the checkpoint revision used, and have the 1B authors check the claims against them. This handoff does not itself copy or independently verify those temporary files.

## 8. Submission checklist

- [ ] Replace the shortened lineage with the complete selected path.
- [ ] Add actual SFT sources and Table X, distinguishing prepared counts from consumed data.
- [ ] Keep final-stage schedule and runtime-code limitations explicit.
- [ ] Label Broad-95 as an exposed diagnostic wherever reported.
- [ ] Do not call the remaining 40 Broad-95 examples globally held out.
- [ ] Scope prompt formats and evaluator settings to the correct checkpoints.
- [ ] Correct or substantiate the historical 1B benchmark and probe numbers.
- [ ] Preserve the investigation evidence and obtain the 1B authors' final verification.

**These updates require documentation and evidence preservation, not another training run.**
