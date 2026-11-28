# Official GenEval 2 results (author-published only), as of 2026-11-23

Conventions used in these notes:
- "Paper" = arXiv 2512.16853v1 (18 Dec 2025), read in full from the arXiv HTML, tables copied cell by cell. URL: https://arxiv.org/html/2512.16853v1
- "Repo" = https://github.com/facebookresearch/GenEval2 at commit a6e82d2 (the current and only head of `main`), README, `evaluation.py`, `soft_tifa_analysis.py` and `geneval2_data.jsonl` read directly.
- All scores are percentages. AM = Soft-TIFA arithmetic mean (atom-level), GM = Soft-TIFA geometric mean (prompt-level).
- Only numbers published by the benchmark authors appear in the Cited Findings. Anything I computed or read off a chart is labelled as such.

---

## 1. What exactly are Soft-TIFA AM and GM, how are they computed, and which is the headline number?

### Takeaway
For each prompt, the judge (Qwen3-VL-8B-Instruct) is asked one templated question per atom and the score for each question is the probability mass the judge puts on the correct answer as its first output token; AM is the arithmetic mean of those probabilities within a prompt, GM is the geometric mean, and both are then averaged arithmetically over the 800 prompts. The authors do not name a single headline number: they report AM and GM side by side, but GM is the variant with the highest human alignment (AUROC 94.5) and the one used in the README's example command.

### Cited Findings

**Definition in the paper**
- Soft-TIFA "generates one question per atom of each prompt using the same templates used to generate GenEval 2, and assigns soft scores to each answer as predicted by the VQA model"; per-image score = mean of P_M(a_i) over the N question-answer pairs (Eq. 3). — [Paper, Sec. 5.2](https://arxiv.org/html/2512.16853v1)
- Arithmetic mean = Soft-TIFA AM, "captures atom-level correctness". Geometric mean = Soft-TIFA GM, "captures prompt-level correctness ... as it penalizes low atom-level scores at the prompt-level (similar to our human prompt-level score calculation, where a prompt is incorrect if any component atom is incorrect)". — [Paper, Sec. 5.2](https://arxiv.org/html/2512.16853v1)
- "Both Soft-TIFA AM and Soft-TIFA GM are averaged arithmetically across the benchmark to obtain a final score." — [Paper, Sec. 5.2](https://arxiv.org/html/2512.16853v1)
- Judge: "We use Qwen3-VL ... as our VQA model"; the introduction specifies Qwen3-VL-8B. — [Paper, Sec. 1 and 5.2](https://arxiv.org/html/2512.16853v1)
- Rewriting is generation-only: "a T2I model sees the rewritten prompt to generate an image, but the evaluation compares that image against the original prompt, for all evaluation methods." — [Paper, Sec. 5.1](https://arxiv.org/html/2512.16853v1)
- Per-skill analysis uses AM and per-atomicity analysis uses GM ("skill is an atom-level concept and compositionality is prompt-level"). — [Paper, Sec. 5.3](https://arxiv.org/html/2512.16853v1); same statement in [Repo README](https://github.com/facebookresearch/GenEval2)

**Exact computation in the official code (commit a6e82d2)**
- Model loaded: `Qwen/Qwen3-VL-8B-Instruct` via `Qwen3VLForConditionalGeneration`, `dtype="auto"`, `device_map="auto"`; README pins `transformers==4.57.0`. — [evaluation.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py), [README](https://github.com/facebookresearch/GenEval2)
- Question sent to the judge: `'{question} Answer in one word.'` with the image; generation is greedy with `max_new_tokens=1`; the score is the softmax probability of the first generated token summed over an answer list. — [evaluation.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py)
- Answer list for yes/no questions: the first token of each of `'Yes'`, `'yes'`, `' yes'`, `' Yes'`. For "How many" questions: the word, its capitalised form, both with a leading space, plus the digit and the digit with a leading space (for example "four", "Four", " four", " Four", "4", " 4"). — [evaluation.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py)
- Final score: `soft_tifa_gm` uses `scipy.stats.gmean` over each prompt's score list, `soft_tifa_am` uses `sum/len`; total = `100 * mean over prompts`. — [evaluation.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py)
- Input is a JSON dict `{prompt: image_filepath}`, so exactly one image per prompt is scored per run. — [evaluation.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py), [README](https://github.com/facebookresearch/GenEval2)
- The mean is taken over `vqa_list`, which is longer than `atom_count` for most prompts: the README says "a" is not counted as an atom but is still evaluated ("in case the T2I model generated more than one of the required object, hence, it is included in the VQA list, but not the atom count"). — [README](https://github.com/facebookresearch/GenEval2)
- Per-skill numbers in `soft_tifa_analysis.py` pool all questions of a skill across the benchmark (micro-average over questions, not over prompts); per-atomicity numbers are the mean per-prompt GM within each atomicity bucket. — [soft_tifa_analysis.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/soft_tifa_analysis.py)
- README/CLI mismatch: the README lists `--method` values as "`vqascore`, `tifa`, or `soft_tifa`", but the script only accepts `vqascore`, `tifa`, `soft_tifa_am`, `soft_tifa_gm`. The README's example command uses `--method soft_tifa_gm`. — [README](https://github.com/facebookresearch/GenEval2), [evaluation.py](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py)

**Benchmark composition (my counts from the official `geneval2_data.jsonl` at a6e82d2)**
- 800 prompts, 100 at each atom_count 3 to 10; 5,200 atoms in total but 6,012 VQA questions (812 extra "How many ...? one" questions for objects introduced with "a"). — [geneval2_data.jsonl](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/geneval2_data.jsonl)
- Questions by skill label: object 2,025; count 2,025 (of which 812 have answer "one"); attribute 1,214; position 662; verb 86. Only 82 of 800 prompts contain a verb question; 519 contain a position question. — [geneval2_data.jsonl](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/geneval2_data.jsonl)
- Vocabulary: 40 objects (20 animate, 20 inanimate; 20 from COCO), 18 attributes, 6 prepositions, 3 transitive verbs (chasing, playing with, jumping over), counts two to seven; 1 to 3 unique objects per prompt. — [Paper, Sec. 4.1 and App. B.1](https://arxiv.org/html/2512.16853v1)

**Which number is the headline**
- Table 3 AUROC against human prompt-level labels (Qwen3-VL judge; Original / Rewritten / Both): TIFA 91.2 / 91.2 / 91.6; VQAScore 93.5 / 90.5 / 92.4; Soft-TIFA AM 92.8 / 92.9 / 93.0; Soft-TIFA GM 94.2 / 94.4 / 94.5. — [Paper, Table 3](https://arxiv.org/html/2512.16853v1)
- The abstract/introduction's single summary figure for the method is GM's AUROC ("Soft-TIFA attains an AUROC of 94.5%"), and the abstract's headline difficulty claim is prompt-level ("the top-performing model achieves only 35.8% accuracy at the prompt-level", a human score). — [Paper, Sec. 1](https://arxiv.org/html/2512.16853v1)
- Table 4 presents AM and GM together with no ranking column or "overall" score. — [Paper, Table 4](https://arxiv.org/html/2512.16853v1)

### Inferences
- GM is the de facto headline (highest human alignment, default in the README example, and the one tied to the paper's "prompt-level" framing), but a faithful report quotes both GM and AM, as the authors do.
- Because the count skill includes 812 "one" questions (40% of all count questions), the per-skill "count" AM is not purely a test of counting two to seven; it also rewards not duplicating a singular object.
- Verb questions are 86 of 6,012 (1.4%), so the verb skill barely moves AM overall, but any prompt with a verb atom takes a large GM hit if the judge gives a low probability. Per-skill verb numbers rest on only 86 questions and are noisy.
- A single zero probability makes a prompt's GM exactly 0, and the first-token answer matching means scores can shift if the tokenizer, chat template or transformers version changes; pinning `transformers==4.57.0` and the 8B Instruct checkpoint is part of the protocol.

### Gaps
- The paper never states whether Table 4's Soft-TIFA numbers were computed on all 800 prompts or on the 400-prompt human-annotated half. The repo's script scores all 800, and third parties treat the Table 4 numbers as 800-prompt scores, but this is not confirmed in the text.
- The paper text says only "Qwen3-VL" / "Qwen3-VL-8B"; that it is the "-Instruct" checkpoint comes from the code only.

---

## 2. Complete author-published score tables for every model evaluated

### Takeaway
The authors have published GenEval 2 scores for exactly eight models (SD 2.1, SDXL, SD3-medium, SD3.5-large, FLUX.1-dev, Bagel with CoT, Qwen-Image, Gemini 2.5 Flash Image), all in arXiv v1. Soft-TIFA AM/GM exist only as overall numbers without rewriting (Table 4); per-skill and per-atomicity breakdowns per model are published only as human scores (Tables 5 and 6), and the paper gives no model sizes, resolutions, sampler settings or seed counts.

### Cited Findings

**Table 4 (Paper v1): Soft-TIFA vs human, without rewriting. This is the only table of Soft-TIFA scores per model.**

| Model (label in Table 4) | Human atom-level | Soft-TIFA AM | Human prompt-level | Soft-TIFA GM |
|---|---|---|---|---|
| SD 2.1 | 33.7 | 40.8 | 2.5 | 5.2 |
| SDXL | 45.3 | 50.1 | 4.3 | 9.1 |
| SD3 (SD 3-medium) | 64.5 | 66.3 | 14.0 | 21.3 |
| SD3.5-large | 67.8 | 69.7 | 14.3 | 22.8 |
| Flux (Flux.1-dev) | 67.0 | 67.1 | 15.3 | 21.1 |
| Bagel+CoT | 71.7 | 70.9 | 16.0 | 23.1 |
| Qwen (Qwen-Image) | 82.0 | 80.8 | 26.8 | 33.8 |
| Gemini (Gemini 2.5 Flash Image) | 84.4 | 82.8 | 31.0 | 44.6 |

Source: [Paper, Table 4](https://arxiv.org/html/2512.16853v1). Caption: "Soft-TIFA evaluation of T2I models on GenEval 2, compared against human-judged scores from Table 2." The human columns equal Table 2's "Without Rewriting" columns, so the Soft-TIFA columns are the no-rewriting condition.

**Table 2 (Paper v1): human evaluation of GenEval 2, with and without GPT-4o rewriting**

| Model | Atom-level, no rewriting | Prompt-level, no rewriting | Atom-level, with rewriting | Prompt-level, with rewriting |
|---|---|---|---|---|
| SD 2.1 | 33.7 | 2.5 | - | - |
| SD XL | 45.3 | 4.3 | - | - |
| SD 3-med* | 64.5 | 14.0 | 69.3 | 15.8 |
| SD 3.5-large* | 67.8 | 14.3 | 69.7 | 19.0 |
| Flux.1-dev* | 67.0 | 15.3 | 80.4 | 29.5 |
| Bagel+CoT | 71.7 | 16.0 | 76.8 | 22.3 |
| Qwen-Image | 82.0 | 26.8 | 85.3 | 35.8 |
| Gemini 2.5 Flash Image | 84.4 | 31.0 | 84.4 | 32.3 |

Source: [Paper, Table 2](https://arxiv.org/html/2512.16853v1). "*" = "These models use CLIP, which truncates the prompt at 77 tokens. This truncates the rewritten prompts." SD 2.1 and SDXL were not evaluated with rewriting because they "were not trained with rewriting".

**Table 5 (Paper v1): human score per skill, per model**

| Model | Object | Attribute | Count | Position | Verb |
|---|---|---|---|---|---|
| SD2.1 | 55.1 | 30.4 | 22.3 | 11.7 | 17.8 |
| SDXL | 74.1 | 42.4 | 28.7 | 16.0 | 28.9 |
| SD3 | 87.0 | 65.5 | 49.9 | 41.0 | 46.7 |
| SD3.5-large | 91.6 | 70.3 | 52.2 | 39.5 | 55.6 |
| Flux | 88.4 | 68.3 | 55.6 | 37.0 | 44.4 |
| Bagel+CoT | 92.9 | 75.9 | 55.6 | 50.6 | 57.8 |
| Qwen | 99.1 | 85.6 | 70.3 | 60.2 | 71.1 |
| Gemini | 99.0 | 91.4 | 70.1 | 70.2 | 86.7 |

Source: [Paper, Appendix D, Table 5](https://arxiv.org/html/2512.16853v1). These are human-judged scores, not Soft-TIFA. The table does not say whether it is the with- or without-rewriting condition.

**Table 6 (Paper v1): human prompt-level score per atomicity, per model**

| Model | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| SD2.1 | 12.0 | 8.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SDXL | 24.0 | 8.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SD3 | 52.0 | 30.0 | 16.0 | 8.0 | 0.0 | 4.0 | 2.0 | 0.0 |
| SD3.5-large | 46.0 | 34.0 | 12.0 | 14.0 | 4.0 | 2.0 | 2.0 | 0.0 |
| Flux | 48.0 | 28.0 | 16.0 | 26.0 | 4.0 | 0.0 | 0.0 | 0.0 |
| Bagel+CoT | 46.0 | 34.0 | 18.0 | 14.0 | 8.0 | 6.0 | 0.0 | 2.0 |
| Qwen | 58.0 | 46.0 | 40.0 | 34.0 | 10.0 | 20.0 | 4.0 | 2.0 |
| Gemini | 58.0 | 58.0 | 42.0 | 36.0 | 18.0 | 20.0 | 12.0 | 4.0 |

Source: [Paper, Appendix D, Table 6](https://arxiv.org/html/2512.16853v1). Human-judged, not Soft-TIFA. Row means equal the Table 2 no-rewriting prompt-level scores (for example SD3: 112/8 = 14.0; Gemini: 248/8 = 31.0), so this table is the no-rewriting condition.

**Per-skill and per-atomicity Soft-TIFA (average of four models only)**
- The paper publishes Soft-TIFA per-skill (AM) and per-atomicity (GM) only as charts averaged over the four "SOTA" models (Flux.1-dev, Bagel, Qwen-Image, Gemini 2.5 Flash Image): Figures 20 and 21. No per-model Soft-TIFA breakdown exists in the paper or repo. — [Paper, Appendix G](https://arxiv.org/html/2512.16853v1)
- The only value stated numerically: verb skill, 4-model average, Soft-TIFA AM 31.4 versus human 65.0. — [Paper, Appendix G](https://arxiv.org/html/2512.16853v1)
- Approximate values I read off the charts (no data labels are printed; roughly plus or minus 1 point): Soft-TIFA AM per skill, 4-model average: object ~94, attribute ~79, count ~60, position ~57, verb 31.4. Soft-TIFA GM per atomicity 3 to 10, 4-model average: ~51, ~50, ~39, ~32, ~23, ~22.5, ~13.5, ~13.5. — [Figure 20](https://arxiv.org/html/2512.16853v1/appendix_figures/plot3_updated_soft_tifa.png), [Figure 21](https://arxiv.org/html/2512.16853v1/appendix_figures/plot4_updated_soft_tifa.png)

**Table 1 (Paper v1): original GenEval, reported vs human (context, not GenEval 2 scores)**

| Model | Reported, no rewriting | Human, no rewriting | Net deviation | Reported, with rewriting | Human, with rewriting | Net deviation |
|---|---|---|---|---|---|---|
| SD 2.1 | 44.8 | 42.5 | -2.4 | - | - | - |
| SD XL | 53.5 | 56.6 | 3.1 | - | - | - |
| SD 3-med* | 69.8 | 75.2 | 5.4 | 79.2 | 85.9 | 6.7 |
| SD 3.5-large* | 69.6 | 77.0 | 7.4 | 82.5 | 92.8 | 10.3 |
| Flux.1-dev* | 62.9 | 73.1 | 10.1 | 79.6 | 95.3 | 15.7 |
| Bagel+CoT | 78.8 | 87.7 | 8.9 | 86.1 | 95.1 | 9.0 |
| Qwen-Image | 81.4 | 92.4 | 11.0 | 87.2 | 94.8 | 7.6 |
| Gemini 2.5-F-I | 75.4 | 93.1 | 17.7 | 82.1 | 96.7 | 14.6 |

Source: [Paper, Table 1](https://arxiv.org/html/2512.16853v1).

**Evaluation settings the authors disclose**
- Models: "SD2.1, SDXL, SD3-medium, and SD3.5-large" plus "Bagel (with thinking enabled), Flux.1-dev, Qwen-Image and Gemini 2.5 Flash Image". — [Paper, Sec. 3.2](https://arxiv.org/html/2512.16853v1)
- Chain-of-thought: only Bagel, run with thinking enabled ("Bagel+CoT") in every table. — [Paper, Sec. 3.2 and Tables 1-6](https://arxiv.org/html/2512.16853v1)
- Rewriting for GenEval 2: GPT-4o with the prompt in Appendix B.2 (three BAGEL-repo in-context examples, "Make sure the detailed prompt is under 110 words"); "researchers are encouraged to use the rewriting technique of their choice". — [Paper, Sec. 4.1 and App. B.2](https://arxiv.org/html/2512.16853v1)
- Human study on GenEval 2: atom-level checklist, 1 annotator per image, "We label 50% of the benchmark in this manner, evenly split across models and rewriting methods". — [Paper, Sec. 4.1](https://arxiv.org/html/2512.16853v1)
- Images per prompt: the official script takes one image path per prompt. — [Repo README](https://github.com/facebookresearch/GenEval2)

**Discrepancies inside the paper (text vs its own tables)**
- Appendix D text says "Gemini struggles the most with counting, achieving only 69.2% accuracy", but Table 5 lists Gemini count 70.1 (and position 70.2). — [Paper, App. D](https://arxiv.org/html/2512.16853v1)
- Appendix D text says Qwen-Image achieves "61.1% accuracy on each" of spatial and verb relations, but Table 5 lists Qwen position 60.2 and verb 71.1; Sec. 4.3 says "only 60% accuracy at relative positions". — [Paper, App. D and Sec. 4.3](https://arxiv.org/html/2512.16853v1)
- Appendix D text says "Flux.1-dev achieves 25% accuracy at atomicity=6", but Table 6 lists 26.0. — [Paper, App. D](https://arxiv.org/html/2512.16853v1)

### Inferences
- Table 6 values are all multiples of 2.0, which implies 50 annotated prompts per atomicity per model per condition, that is 400 human-annotated prompts per model (consistent with "50% of the benchmark"). Human scores therefore rest on 400 prompts and one annotator each.
- My arithmetic check of Table 5 and Table 6 against Figures 6/7: the 4-model human averages are object 94.85, attribute 80.3, count 62.9, position 54.5, verb 65.0 (matches the stated 65.0), and per atomicity 52.5, 41.5, 29.0, 27.5, 10.0, 11.5, 4.0, 2.0. This confirms Table 5 is internally consistent with the stated 65.0 and that the three text/table mismatches above are typos or leftovers in the prose rather than in the tables.
- The judge is more generous than humans at the bottom of the range and stricter at the top on AM (SD 2.1: +7.1; SDXL: +4.8; Gemini: -1.6; Qwen: -1.2), while GM is above the human prompt-level score for every model (from +2.7 for SD 2.1 to +13.6 for Gemini). GM is not an estimate of "percent of prompts fully correct"; it is a soft score that runs systematically higher.
- GM spreads the top models more than humans do: Gemini leads Qwen by 10.8 GM but only 4.2 human prompt-level points.
- No author-published Soft-TIFA number exists for any model with prompt rewriting. Any "with rewriting" Soft-TIFA figure in other sources is third-party.

### Gaps
- Not published by the authors anywhere I could find: parameter counts, image resolution, number of sampling steps, CFG scale, sampler, seed(s), number of images per prompt, which checkpoint/API version of each model (for example which FLUX.1-dev revision, which Gemini 2.5 Flash Image API date). The 2512.16853v1 text contains none of these.
- Per-model Soft-TIFA per-skill and per-atomicity numbers: not published (only 4-model average charts without data labels).
- Soft-TIFA AM/GM with rewriting: not published per model (only used inside the AUROC computation of Table 3).
- Whether Table 5 (per-skill human scores) is the no-rewriting condition is not stated; Table 6 is, by my row-mean check.
- I did not download the PDF or TeX source; all tables were taken from the arXiv HTML rendering of v1. A conversion error in the HTML is possible but unlikely given the row-mean checks above.

---

## 3. Later versions, camera-ready, repo or leaderboard updates adding models

### Takeaway
There are none. As of 2026-11-23 arXiv 2512.16853 has only v1 (18 Dec 2025), the GitHub repo has three commits (last one 8 Jan 2026, README edits only) and contains no results, and the authors have published no scores for any model beyond the original eight. Every GenEval 2 number in circulation for FLUX.2, Z-Image, Qwen-Image variants, Nano Banana Pro, GPT-Image, Imagen 4, SANA, PixArt, Janus, Show-o and similar is third-party.

### Cited Findings
- arXiv submission history lists a single version: "[v1] Thu, 18 Dec 2025 18:26:56 UTC (19,415 KB)". Requesting https://arxiv.org/abs/2512.16853v2 returns HTTP 404. No journal reference or comments field is shown. — [arXiv abs page](https://arxiv.org/abs/2512.16853)
- Repo commit history on `main` (only branch): b323bf4 "Initial commit" 2025-12-18; c088ab7 "Update README.md" 2026-01-08; a6e82d2 "Update README.md" 2026-01-08. Last push 2026-01-08. — [GitHub API, commits](https://api.github.com/repos/facebookresearch/GenEval2/commits), [repo](https://github.com/facebookresearch/GenEval2)
- Repo file list at a6e82d2: CODE_OF_CONDUCT.md, CONTRIBUTING.md, LICENSE, README.md, evaluation.py, soft_tifa_analysis.py, geneval2_data.jsonl, figures/soft_tifa.png. No results folder, no leaderboard file, no rewritten-prompt file, no generated images. — [GitHub API, tree](https://api.github.com/repos/facebookresearch/GenEval2/git/trees/main?recursive=1)
- The README contains no score table and no model list; its only links are the arXiv paper and the repo itself. — [Repo README](https://github.com/facebookresearch/GenEval2)
- Issues: exactly one, #1 "Script for generating new prompts?" opened 2026-04-03, still open, one non-author comment ("thanks folks"); no pull requests. Nothing about results or new models. — [GitHub API, issues](https://api.github.com/repos/facebookresearch/GenEval2/issues?state=all)
- The eight models in v1 are the only ones the authors evaluated on GenEval 2. Models such as Show-o, Janus, Emu3, SEED-X, MetaQueries, OmniGen, BLIP3-o and Transfusion are mentioned in the paper only as prior users of the original GenEval, not as evaluated models. — [Paper, Sec. 1 and 3.1](https://arxiv.org/html/2512.16853v1)
- The Hugging Face paper page for 2512.16853 links no models, datasets or Spaces. — [HF paper page](https://huggingface.co/papers/2512.16853)

### Inferences
- The arXiv HTML shows a stray "date: August 24, 2026" in the front matter. This is almost certainly the LaTeX `\today` macro evaluated when arXiv re-rendered the HTML, not a revision date; the version banner on the same page reads "arXiv:2512.16853v1 [cs.CV] 18 Dec 2025".
- Because the official table stops at models available in late 2025, any comparison against FLUX.2, Z-Image, Nano Banana Pro, GPT-Image-1.5 and so on has to cite third-party papers, each with its own generation settings. Those belong in a separate, clearly labelled table.

### Gaps
- I found no evidence of a peer-reviewed or camera-ready version (web search for the title with OpenReview/ICML/ECCV/NeurIPS returned only the arXiv preprint and aggregators). I did not query OpenReview or conference proceedings directly, so acceptance at a 2026 venue under the same title cannot be fully ruled out; arXiv shows no journal-ref.
- The arXiv export API did not return data from this machine, so the "single version" finding rests on the abs page listing and the 404 for v2.

---

## 4. Seed variance, confidence intervals, judge-human agreement per skill, and how scores should be compared

### Takeaway
The paper reports no seed variance, no confidence intervals and no significance tests for any GenEval 2 number. Its validity evidence is AUROC against human prompt-level labels (GM 94.5 with Qwen3-VL) plus a ranking check, and its one explicit caveat about the judge is that it is much stricter than humans on verbs (31.4 vs 65.0, average of four models).

### Cited Findings
- No statement about seeds, repeated generations, standard deviations or confidence intervals appears anywhere in the v1 text or the README. — [Paper](https://arxiv.org/html/2512.16853v1), [Repo README](https://github.com/facebookresearch/GenEval2)
- Human alignment is measured with AUROC against human prompt-level labels: with Qwen3-VL, Soft-TIFA GM 94.2 (original prompts) / 94.4 (rewritten) / 94.5 (both); Soft-TIFA AM 92.8 / 92.9 / 93.0. — [Paper, Table 3](https://arxiv.org/html/2512.16853v1)
- Table 7, AUROC by judge model (VQAScore / TIFA / Soft-TIFA AM / Soft-TIFA GM), "Both" prompt sets: Qwen3-VL 92.4 / 91.6 / 93.0 / 94.5; Qwen2.5-VL 88.1 / 90.0 / 91.7 / 93.0; Qwen2-VL 87.0 / 89.8 / 92.2 / 93.0; GPT-4o 91.2 / 86.6 / 88.4 / 90.6. Original prompts: Qwen3-VL 93.5 / 91.2 / 92.8 / 94.2; Qwen2.5-VL 89.8 / 90.5 / 92.0 / 92.9; Qwen2-VL 89.1 / 90.7 / 92.4 / 93.1; GPT-4o 92.1 / 88.2 / 89.8 / 91.7. Rewritten prompts: Qwen3-VL 90.5 / 91.6 / 92.9 / 94.4; Qwen2.5-VL 85.2 / 88.8 / 90.8 / 92.6; Qwen2-VL 83.7 / 88.2 / 91.4 / 92.5; GPT-4o 89.6 / 83.9 / 86.0 / 88.8. — [Paper, Appendix F, Table 7](https://arxiv.org/html/2512.16853v1)
- Table 3 and Table 7 disagree on one cell: TIFA with Qwen3-VL on rewritten prompts is 91.2 in Table 3 and 91.6 in Table 7. — [Paper, Tables 3 and 7](https://arxiv.org/html/2512.16853v1)
- Ranking: "Soft-TIFA largely retains the ranking of human-scored T2I models." — [Paper, Sec. 5.4](https://arxiv.org/html/2512.16853v1)
- Per-skill agreement: trends "are largely mirrored for both skills and levels of compositionality ... The lone exception is the 'verb' skill, in which VQA models are stricter than human judgment". Appendix G quantifies it: the VQA model awards "a score of 31.4 compared to human judgment at 65.0" (4-model average) and adds that "VQA-based methods are only as strong as their underlying VQA models are". — [Paper, Sec. 5.3 and Appendix G](https://arxiv.org/html/2512.16853v1)
- Soft scores compress the range: "high scores are slightly lower (e.g., where Soft-TIFA assigned a score of 0.99 instead of 1), and low scores are slightly higher ... We focus on the trends the results follow." — [Paper, Appendix G](https://arxiv.org/html/2512.16853v1)
- Human-label reliability: GenEval 2 images were labelled by 1 annotator each, justified by a 200-item pilot with "91% unanimous scoring across 3 annotators"; the earlier GenEval study used 3 annotators with 85.1% unanimous. — [Paper, Sec. 4.1 and 3.2](https://arxiv.org/html/2512.16853v1)
- Drift caveat: Soft-TIFA GM shows "less of a drop in human-alignment AUROC after each VQA model's release" than VQAScore, but "it is entirely possible that greater distribution shift over a longer period of time may cause Soft-TIFA GM to show the same drift"; the authors "highlight the need to audit and update evaluation components as time passes". — [Paper, Sec. 5.5](https://arxiv.org/html/2512.16853v1)
- Guidance on comparison that the authors do give: use AM for atom-level and per-skill claims and GM for prompt-level and per-atomicity claims; evaluate against the original prompt even when generating from a rewritten one; prefer open-source judges over GPT-4o because closed models change and can be deprecated. — [Paper, Sec. 5.1-5.5](https://arxiv.org/html/2512.16853v1), [Repo README](https://github.com/facebookresearch/GenEval2)
- In the context of the original GenEval, the authors call a 17.7-point error "very significant, given that many research papers report gains of 2-3% over previous models". — [Paper, Sec. 3.3](https://arxiv.org/html/2512.16853v1)

### Inferences
- The authors provide no noise floor, so there is no official basis for calling a 1 to 2 point GM difference meaningful. With one image per prompt and 800 prompts, single-run differences of that size should be treated as unresolved unless multiple seeds are run.
- The official protocol leaves resolution, steps, CFG, seed and rewriter unspecified, so third-party numbers for the same checkpoint legitimately differ. A comparison against the official table is only like-for-like if the no-rewriting condition, original prompts for scoring, the 8B Instruct judge, and transformers 4.57.0 are all matched.
- The human-vs-judge gaps in Table 4 (AM within about 1.5 points of human for the four strongest models, but +5 to +7 for SD 2.1 and SDXL) suggest AM over-credits weak models. A small model's AM near 50 probably corresponds to a human atom-level score in the mid-40s, as it does for SDXL (50.1 vs 45.3).
- AUROC was computed on prompt-level labels pooled over models; the paper gives no per-skill AUROC or per-skill accuracy of the judge other than the verb comparison, so the size of judge error on count and position is known only from the charts (count ~60 vs 62.9 human, position ~57 vs 54.5 human; my chart readings against my Table 5 averages).

### Gaps
- No author-published seed variance, bootstrap interval or run-to-run reproducibility figure exists. The only variance estimate I am aware of is third-party and is out of scope for this note.
- No per-model or per-skill judge accuracy table; the verb gap is given only as a 4-model average.
- No study by the authors of judge size (other Qwen3-VL sizes), quantisation, image resolution fed to the judge, or transformers version sensitivity.

---

## 5. Is there an official submission process or leaderboard?

### Takeaway
No. There is no official leaderboard, project page, Hugging Face Space or dataset, or submission process; the benchmark is self-serve through the GitHub repo, and the only author-published scores are the tables in arXiv v1.

### Cited Findings
- The paper's only release pointer is the repo: "We release our new benchmark and evaluation method to support further research at https://github.com/facebookresearch/GenEval2." — [Paper, Sec. 1](https://arxiv.org/html/2512.16853v1)
- The README describes a self-run workflow (generate one image per prompt, run `evaluation.py`, then `soft_tifa_analysis.py`) and says nothing about submitting results; "Contributing" points only to CONTRIBUTING.md. The repo has no homepage URL set and GitHub Discussions are disabled. — [Repo README](https://github.com/facebookresearch/GenEval2), [GitHub API, repo metadata](https://api.github.com/repos/facebookresearch/GenEval2)
- The Hugging Face paper page lists no linked Space, dataset or model. — [HF paper page](https://huggingface.co/papers/2512.16853)
- A Hugging Face Spaces search for "geneval" returned a single unrelated Space (`vuihocrnd/gen_evaluation`, created 2024-10-02) and nothing for GenEval 2. — [HF Spaces API search](https://huggingface.co/api/spaces?search=geneval&limit=100)
- Licence: README states CC BY-NC 4.0 for the repo; the arXiv paper itself is CC BY-NC-SA 4.0. — [Repo README](https://github.com/facebookresearch/GenEval2), [Paper](https://arxiv.org/html/2512.16853v1)
- Contacts given in the paper for correspondence: Amita Kamath, Yushi Hu, Marjan Ghazvininejad. — [Paper, front matter](https://arxiv.org/html/2512.16853v1)

### Inferences
- Third-party aggregator pages that present a "GenEval 2 leaderboard" are not affiliated with the authors and mix settings; they should not be described as official.
- To have a number listed anywhere "official", the only route today would be opening an issue or pull request on the repo, and nothing suggests the authors maintain a results list.

### Gaps
- Hugging Face dataset search could not be completed (direct API calls from this machine failed; only the Spaces search and the paper page were fetched through the web tool), so an author-uploaded dataset mirror cannot be fully excluded. None is linked from the paper, README or HF paper page.
- I did not check the authors' personal websites or social media for informal result updates.
