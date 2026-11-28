"""GEdit-Bench (Step1X-Edit, arXiv 2504.17761) scoring with the benchmark's open judge.

Stage 1 (modal_human_fix.py --action gedit_gen) writes the edited images to /cache/gedit/{run}/fullset/{task}/en/{key}.png.
Stage 2 (this file) scores them with Qwen2.5-VL-72B-Instruct-AWQ, the judge of the official `--backbone qwen25vl`
path, using the official VIEScore prompts, image sizing, score parser and aggregation from the Step1X-Edit repo.
The one deviation from the official script: the judge is served with vLLM (batched, greedy) instead of
transformers + autoawq one sample at a time, which is about ten times cheaper. `--run step1x` scores the
Step1X-Edit outputs the authors released (Shiyu95/gedit_results) through the same code, to check that the
numbers line up with the published Q_SC / Q_PQ / Q_O.

  modal run training/modal_gedit.py --run model_v2_768g
  modal run training/modal_gedit.py --run step1x            # calibration against the published 7.39 / 7.28 / 7.07 (v1.0)
"""
import modal

app = modal.App("hobbylm-gedit")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
JUDGE = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"
img = (modal.Image.debian_slim(python_version="3.11")
       .apt_install("git")
       .pip_install("vllm", "datasets", "pillow", "regex", "huggingface_hub")
       .run_commands("git clone --depth 1 https://github.com/stepfun-ai/Step1X-Edit.git /opt/step1x")
       .env({"HF_HOME": "/hf"}))
GROUPS = ["background_change", "color_alter", "material_alter", "motion_change", "ps_human", "style_change",
          "subject-add", "subject-remove", "subject-replace", "text_change", "tone_transfer"]


@app.function(image=img, gpu="H100", timeout=3 * 60 * 60, volumes={"/cache": vol, "/hf": hf_vol})
def judge(run: str, limit: int = 0, pick: str = ""):
    import os, sys, io, math, json, base64, glob, collections
    from PIL import Image
    from datasets import load_dataset
    sys.path.insert(0, "/opt/step1x/GEdit-Bench/viescore")
    import vie_prompts
    from utils import mllm_output_to_dict

    ds = load_dataset("stepfun-ai/GEdit-Bench", split="train")
    idx = [i for i, l in enumerate(ds["instruction_language"]) if l == "en"]

    # ---- locate the edited image of every sample ----
    paths = {}
    if run == "step1x":                                         # outputs released by the benchmark authors
        from huggingface_hub import HfApi, snapshot_download
        files = HfApi().list_repo_files("Shiyu95/gedit_results", repo_type="dataset")
        print("released results, top level:", sorted({f.split("/")[0] for f in files}), "| files:", len(files), flush=True)
        print("example paths:", [f for f in files if "/en/" in f][:3], flush=True)
        en = [f for f in files if "/en/" in f and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and (pick in f)]
        roots = sorted({f.split("/fullset/")[0] for f in en if "/fullset/" in f})
        print("candidate result sets:", roots, flush=True)
        root = roots[0] if roots else ""
        en = [f for f in en if f.startswith(root + "/")]
        d = snapshot_download("Shiyu95/gedit_results", repo_type="dataset", allow_patterns=en)
        for f in en:
            paths[os.path.splitext(os.path.basename(f))[0]] = os.path.join(d, f)
        print(f"using {root!r}: {len(paths)} images", flush=True)
    else:
        for p in glob.glob(f"/cache/gedit/{run}/fullset/*/en/*"):
            paths[os.path.splitext(os.path.basename(p))[0]] = p
    keys = ds["key"]
    idx = [i for i in idx if keys[i] in paths]
    if limit:
        idx = idx[::max(1, len(idx) // limit)][:limit]
    print(f"{len(idx)} English samples with an edited image", flush=True)

    # ---- official prompts and image sizing (run_gedit_score.py, viescore/__init__.py task "tie") ----
    ctx = vie_prompts._context_no_delimit
    SC = "\n".join([ctx, vie_prompts._prompts_0shot_two_image_edit_rule, vie_prompts._prompts_0shot_tie_rule_SC])
    PQ = "\n".join([ctx, vie_prompts._prompts_0shot_rule_PQ])

    def dims(im):
        w = math.sqrt(512 * 512 * im.width / im.height)
        return int(w), int(w / (im.width / im.height))

    def url(im):
        b = io.BytesIO(); im.save(b, format="PNG")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}

    msgs, meta = [], []
    for i in idx:
        r = ds[i]
        a = r["input_image_raw"].convert("RGB"); a = a.resize(dims(a))
        b = Image.open(paths[r["key"]]).convert("RGB"); b = b.resize(dims(b))
        msgs.append([{"role": "user", "content": [url(a), url(b), {"type": "text", "text": SC.replace("<instruction>", r["instruction"])}]}])
        msgs.append([{"role": "user", "content": [url(b), {"type": "text", "text": PQ}]}])
        meta.append({"key": r["key"], "task": r["task_type"], "instruction": r["instruction"], "inter": bool(r["Intersection_exist"])})
    print(f"{len(msgs)} judge calls prepared", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=JUDGE, max_model_len=8192, limit_mm_per_prompt={"image": 2}, gpu_memory_utilization=0.92, seed=42)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    outs = []
    for j in range(0, len(msgs), 64):
        outs += [o.outputs[0].text for o in llm.chat(msgs[j:j + 64], sp, use_tqdm=False)]
        print(f"judged {len(outs)}/{len(msgs)}", flush=True)

    bad = 0
    for k, m in enumerate(meta):
        sc = mllm_output_to_dict(outs[2 * k]) or mllm_output_to_dict(outs[2 * k], give_up_parsing=True)
        pq = mllm_output_to_dict(outs[2 * k + 1]) or mllm_output_to_dict(outs[2 * k + 1], give_up_parsing=True)
        try:
            m["sc"], m["pq"] = float(min(sc["score"])), float(min(pq["score"]))
        except Exception:
            bad += 1; m["sc"] = m["pq"] = 0.0
        m["o"] = math.sqrt(m["sc"] * m["pq"])
        m["sc_raw"], m["pq_raw"] = outs[2 * k][:300], outs[2 * k + 1][:300]

    # ---- official aggregation (calculate_statistics.py): mean per task, then the mean of the 11 task means ----
    def table(rows, name):
        by = collections.defaultdict(list)
        for m in rows:
            by[m["task"]].append(m)
        mean = lambda xs: sum(xs) / max(1, len(xs))
        L = [f"{name}: {len(rows)} edits", f"{'task':20s}{'SC':>8s}{'PQ':>8s}{'O':>8s}{'n':>6s}"]
        avg = []
        for g in GROUPS:
            if by[g]:
                t = [mean([m[k] for m in by[g]]) for k in ("sc", "pq", "o")]
                avg.append(t); L.append(f"{g:20s}{t[0]:8.3f}{t[1]:8.3f}{t[2]:8.3f}{len(by[g]):6d}")
        a = [mean([t[k] for t in avg]) for k in range(3)]
        L.append(f"{'AVERAGE':20s}{a[0]:8.3f}{a[1]:8.3f}{a[2]:8.3f}")
        return "\n".join(L)

    txt = "\n\n".join([f"GEdit-Bench-EN | {run} | judge {JUDGE} (vLLM, greedy) | unparsed {bad}",
                       table(meta, "Full set"), table([m for m in meta if m["inter"]], "Intersection subset"),
                       "Published, GEdit-Bench-EN full set, Qwen2.5-VL-72B judge (Step1X-Edit repo, EVAL.md): Q_SC / Q_PQ / Q_O\n"
                       "  Step1X-Edit v1.0  7.39 / 7.28 / 7.07\n  Step1X-Edit v1.1  7.65 / 7.41 / 7.35"])
    print(txt, flush=True)
    return {"txt": txt, "per": json.dumps(meta)}


@app.function(image=img, gpu="L40S", timeout=60 * 60, volumes={"/cache": vol, "/hf": hf_vol})
def ocr(runs: str):
    """Text benchmark scoring: a VLM reads each image in /cache/textbench/{run}/ and the reading is compared
    with the requested text. exact = same words in the same order and nothing else; all_words = every requested
    word appears correctly spelled; word_acc = share of requested words that appear."""
    import io, re, json, base64
    from PIL import Image
    from vllm import LLM, SamplingParams
    Q = ("Read the text that is written in this image. Reply with only the text exactly as it is written, "
         "in reading order, and nothing else. If there is no readable text, reply NONE.")
    msgs, meta = [], []
    for run in runs.split(","):
        for i, m in enumerate(json.load(open(f"/cache/textbench/{run}/meta.json"))):
            b = io.BytesIO(); Image.open(f"/cache/textbench/{run}/{i:03d}.png").convert("RGB").save(b, format="PNG")
            msgs.append([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}},
                {"type": "text", "text": Q}]}])
            meta.append({"run": run, "i": i, **m})
    llm = LLM(model="Qwen/Qwen3-VL-8B-Instruct", max_model_len=4096, limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.9, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    outs = []
    for j in range(0, len(msgs), 64):
        outs += [o.outputs[0].text for o in llm.chat(msgs[j:j + 64], sp, use_tqdm=False)]
    words = lambda t: re.sub(r"[^A-Z0-9 ]", " ", t.upper()).split()
    for m, o in zip(meta, outs):
        want, got = words(m["text"]), words(o)
        m["read"] = o.strip()[:80]
        m["exact"] = float(want == got)
        m["all_words"] = float(all(w in got for w in want))
        m["word_acc"] = sum(w in got for w in want) / len(want)
        m["n_words"] = len(want)
    L = ["Text benchmark (100 prompts: 40 one-word, 40 two-word, 20 three-word), read by Qwen3-VL-8B",
         f"{'run':40s}{'exact':>8s}{'all_words':>11s}{'word_acc':>10s} | all_words by 1 / 2 / 3 words"]
    for run in runs.split(","):
        r = [m for m in meta if m["run"] == run]
        mean = lambda k, rows: sum(x[k] for x in rows) / max(1, len(rows))
        by = " / ".join(f"{mean('all_words', [x for x in r if x['n_words'] == n]):.2f}" for n in (1, 2, 3))
        L.append(f"{run:40s}{mean('exact', r):8.2f}{mean('all_words', r):11.2f}{mean('word_acc', r):10.2f} | {by}")
    txt = chr(10).join(L)
    print(txt, flush=True)
    return {"txt": txt, "per": json.dumps(meta)}


@app.local_entrypoint()
def main(run: str = "model_v2_768g", limit: int = 0, pick: str = "", action: str = "judge"):
    import os
    if action == "ocr":                                     # --run "a,b,c" = folders under /cache/textbench/
        r = ocr.remote(run)
        os.makedirs("eval/text", exist_ok=True)
        tag = run.split(",")[0]
        open(f"eval/text/ocr_{tag}.txt", "w", encoding="utf-8").write(r["txt"])
        open(f"eval/text/ocr_{tag}_per_sample.json", "w", encoding="utf-8").write(r["per"])
        print(r["txt"])
        return
    r = judge.remote(run, limit, pick)
    os.makedirs("eval/edit_bench", exist_ok=True)
    tag = f"gedit_{run}" + (f"_n{limit}" if limit else "")
    open(f"eval/edit_bench/{tag}.txt", "w", encoding="utf-8").write(r["txt"])
    open(f"eval/edit_bench/{tag}_per_sample.json", "w", encoding="utf-8").write(r["per"])
    print(r["txt"])
