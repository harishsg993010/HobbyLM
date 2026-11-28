# Harish — changes needed in the HobbyLM-1B paper section

Please apply the following edits to `hobbylm (4).pdf`. These cover our **1B work only**. The SFT lineage and data appendix already added should stay.

For each edit below, the quoted replacement is the text to put in the paper. The instructions are not manuscript text. No local file paths or internal audit reports need to appear in the paper.

## 1. Training duration — §6.2, “Compute” paragraph

**Remove:** the claim that main pretraining took 68 hours and annealing took another 8 hours, giving 76 hours and 304 GPU-hours.

We remember the duration as approximately 68 or 76 hours, but cannot establish which from the retained records. Also, 95,367 × 2.57 seconds equals 68.1 hours for all steps, so the current breakdown is inconsistent. Please do not invent an eight-hour explanation or label this an ablation.

**Replace the duration sentences with:**

> Pretraining comprised 95,367 optimization steps. The exact end-to-end wall-clock duration could not be verified from the retained records, so we do not report a measured total training duration or GPU-hour count.

**Also:** remove the “whole-run average of 2.57 s/step” sentence unless its original timing record can be recovered. Keep separately measured timing results only if their records support them. The $1,167 billing claim is addressed in item 6.

## 2. Router precision — §6.4, “Router precision” paragraph

**Remove:** the claims that the released model “must” use fp32 routing, expert agreement fell to 62%, and output agreement fell from 97.6% to 61%. Also remove the unverified claim about how often the eighth and ninth scores are closer than bf16 can resolve.

**Replace the router discussion, stopping before the quantization spot-check sentence, with:**

> The released implementation uses fp32 routing. A saved precision diagnostic showed changes in routing statistics under bf16, but did not establish a benchmark degradation. These observations do not demonstrate that fp32 routing is universally necessary.

Do not substitute “89% of tokens went to one expert” or “routing collapsed.” The available statistic does not establish those claims for this top-8 router.

## 3. Quantization — §6.4, seven-prompt spot check

**Replace the sentence beginning “On a 7-prompt spot check…” with:**

> On seven fixed prompts, Q8_0 reproduced the recorded Hugging Face fp32 outputs on all seven, and Q4_K_M on six; F32 GGUF also matched six. Relative to F32 GGUF, perplexity increased by approximately 0.02% for Q8_0 and 1.1% for Q4_K_M on a corpus composed of evaluation prompts and model-generated answers. These are limited compatibility and quantization checks, not a broad capability evaluation.

This distinguishes the two references: Hugging Face for output agreement, F32 GGUF for perplexity.

## 4. MLX contribution — Appendix G

**Replace the shared contribution bullet:**

> built HobbyLM-1B-Instruct and its GGUF and MLX releases;

**With:**

> built HobbyLM-1B-Instruct and its GGUF release;

**Add a separate sentence:**

> Prabhurajhan R. developed the HobbyLM-1B MLX implementation for Apple Silicon.

Prabhurajhan built and tested MLX. Keep any specific Mac speed or parity measurements out until he supplies the test details. Leave his existing Computer Use contribution intact.

## 5. AI assistance — acknowledgements or a dedicated disclosure

**Add the following after author confirmation that it accurately describes our use:**

> **AI assistance.** For the HobbyLM-1B work, the authors used Anthropic’s Claude through Claude Code and OpenAI’s Codex to assist with writing and debugging data-preparation, training, evaluation, conversion and release scripts; inspecting and summarizing saved experimental artifacts; and drafting and revising documentation and portions of the manuscript. The authors take responsibility for the manuscript and its claims.

This statement concerns our 1B work; it does not describe tools used for other authors’ sections.

## 6. Claims needing original records before submission

We could not locate supporting records for the following claims. Please check whether you have them. **If no record is available, remove the numerical claim rather than adding “approximately.”**

| Location / claim | Change if no supporting record is found |
|---|---|
| §6.1: tokenizer comparison using approximately 200 MB and 4.19% | Remove the numerical comparison; retain the documented tokenizer description. |
| Table 15 and the separate 2.49 s check | Remove unsupported measurements and related speed/memory comparisons. Remove the derived 193 TFLOP/s and 19.5% / 25% MFU figures if their timing basis cannot be established. |
| §6.2: $1,167 billing | Remove the cost sentence. |
| Acknowledgements: $478 credits | Remove the amount; retain the acknowledgement only if the support itself is confirmed. |
| Annealing loss: 2.34 | Remove the unsupported loss value. |
| §6.4, “What the anneal changed”: validation loss 3.41 → 3.55 | Remove the quantitative paragraph and its interpretation unless comparable validation measurements can be recovered. |
| Provider attribution for the four-H200 pretraining run | Name the provider only if confirmed for that particular run. |

Table 17 describes a **130M experiment**, despite appearing beside the 1B discussion. Its 40.70 / 43.34 results need confirmation from that experiment’s owner; they are not results we can verify from our 1B records.

## 7. Keep these existing corrections

No rewrite is needed for the following; please preserve them:

- Base seven-task average **47.54** and SFT average **48.34**, with their individual scores and evaluation settings.
- Full lineage: **base → 2K extension → function-calling pilot → plain-RoPE 4K R2 → recovery step500 → step750 → step2750 → step3450**.
- SFT data-source table and the distinction between configured mixture shares and reconstructed consumption.
- **3.62 billion training positions** versus **78.1 million supervised tokens**; do not treat these as the same quantity.
- IFEval’s generation cap, capped-response count and overlap disclosure.
- The failed R2 long-context retrieval result; a 4,096-token training length is not proof of reliable 4K retrieval.
- Broad95’s training-exposure limitation and the mixed prompt-format caveats.
- The requirement for the supplied patched llama.cpp/Ollama implementation in the tested local deployment route.

Before submission, search the abstract, tables, conclusion and appendices for older versions of the claims changed above, so the paper remains consistent.
