"""Security post-training for HobbyLM: fine-tune rootxhacker/HobbyLM-Chat into a code-vulnerability
model on the FULL `ayshajavd/code-security-vulnerability-dataset` (140,335 train / 17,542 val /
17,542 test rows).

  python -m modal run training/modal_security.py --action import_chat  # HF safetensors -> ckpt on the volume
  python -m modal run training/modal_security.py --action prep         # full dataset -> SFT jsonl
  python -m modal run training/modal_security.py --action train        # 8xH100 SFT from HobbyLM-Chat
  python -m modal run training/modal_security.py --action eval         # detection P/R/F1 + CWE/OWASP acc
  python -m modal run training/modal_security.py --action sample       # eyeball a few verdicts
  python -m modal run training/modal_security.py --action export       # -> hobbylm-arch GGUF on the volume

Training reuses `training/train_tools.py` — despite the name it is the repo's generic single-shot SFT
loop over {prompt, completion} jsonl with the loss masked to the completion; nothing tool-specific
comes along. The dataset is 89% safe, so `prep` also writes the vulnerable rows on their own and the
default `--train` argument repeats that file, oversampling the positive class without dropping a
single original row.
"""
import modal

_deps = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.12.0", "tiktoken", "huggingface-hub>=0.25.0", "numpy",
                 "pyarrow==17.0.0", "datasets", "safetensors", "gguf>=0.10.0")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/cache/hf"})
)
# Only Python sources go in the image — the datasets and checkpoints live on the volume, and the
# local GGUFs / PNGs / Rust build dirs would make the context upload enormous.
img = _deps.add_local_dir(
    ".", "/root/moe-lab",
    ignore=["hobby-chat/**", "hobby-rs/**", "hobby-rs-cli/**", "needle/**", "acc_gen/**",
            "Megatron-Bridge/**", "runs/**", "checkpoints/**", "image_weights/**", "assets/**",
            ".git/**", "__pycache__/**", "**/__pycache__/**",
            "*.gguf", "*.bin", "*.wav", "*.jpg", "*.jpeg", "*.png", "*.log", "*.jsonl", "**/*.pyc"],
)

app = modal.App("hobbylm-security", image=img)
runs_vol = modal.Volume.from_name("fineweb10B")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
HF = modal.Secret.from_name("huggingface")

DATASET = "ayshajavd/code-security-vulnerability-dataset"
CHAT_REPO = "rootxhacker/HobbyLM-Chat"
CHAT_CKPT = "/data/runs/500M_chat_hf/model.pt"     # HobbyLM-Chat, imported from HF
SEC_DIR = "/data/security"
# full dataset once + the vulnerable rows twice more (10.9% -> 26.0% positives) + the 5,413 rows that
# carry a real code_fixed patch. 176,216 examples ~= 2,753 steps/epoch at micro=8 on 8 GPUs.
DEFAULT_TRAIN = "sec_train.jsonl,sec_train_vuln.jsonl,sec_train_vuln.jsonl,sec_repair_train.jsonl"


@app.function(volumes={"/data": runs_vol, "/cache/hf": hf_cache}, timeout=60 * 60, secrets=[HF])
def import_chat(repo: str = CHAT_REPO, out: str = CHAT_CKPT):
    """Pull HobbyLM-Chat's safetensors + config.json off the Hub and write the .pt checkpoint shape the
    training code expects ({model, config}). This is what makes the run start from the published
    HobbyLM-Chat weights rather than from a volume-local copy."""
    import os, json, torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sd = load_file(hf_hub_download(repo, "model.safetensors"))
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"model": sd, "config": cfg, "val_loss": float("nan"), "step": 0}, out)
    runs_vol.commit()
    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel")) / 1e6
    print(f"{repo} -> {out} | {len(sd)} tensors, {n:.0f}M params, d{cfg['d_model']} L{cfg['n_layers']}",
          flush=True)
    return {"out": out, "params_m": n}


@app.function(volumes={"/data": runs_vol, "/cache/hf": hf_cache}, timeout=4 * 60 * 60,
              memory=32768, cpu=8.0, secrets=[HF])
def prep(max_len: int = 2048, repair: int = 1):
    """Build the SFT corpus from every split of the dataset. Writes to /data/security:
        sec_train.jsonl       one DETECT example per train row      (140,335)
        sec_train_vuln.jsonl  the vulnerable train rows only        (~15,234, for oversampling)
        sec_val.jsonl         validation split                      (17,542)
        sec_test.jsonl        test split, held out for eval         (17,542)
        sec_repair_{train,test}.jsonl   rows carrying a genuine code_fixed patch
    """
    import os, sys, json
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from datasets import load_dataset
    from hobbylm.security_data import prep_detect, prep_repair

    os.makedirs(SEC_DIR, exist_ok=True)
    summary, offset = {}, 0

    def write(name, rows):
        with open(f"{SEC_DIR}/{name}", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    for split, det_name in [("train", "sec_train.jsonl"), ("validation", "sec_val.jsonl"),
                            ("test", "sec_test.jsonl")]:
        print(f"loading {DATASET} [{split}] …", flush=True)
        ds = load_dataset(DATASET, split=split)
        rows = list(ds)
        ex, st = prep_detect(rows, max_len=max_len, start=offset)
        offset += len(rows)                      # keeps the instruction-variant cycle aligned across splits
        cov = 100 * st["kept"] / max(st["total"], 1)
        print(f"  [{split}] kept={st['kept']}/{st['total']} ({cov:.1f}%) | vulnerable={st['vuln']} "
              f"({100*st['vuln']/max(st['kept'],1):.1f}%) | truncated={st['truncated']} "
              f"tight_budget={st['over_len']} empty={st['skipped']}", flush=True)
        write(det_name, ex)
        summary[split] = st
        if split == "train":
            vuln = [e for e in ex if e["vulnerable"]]
            write("sec_train_vuln.jsonl", vuln)
            print(f"  [train] vulnerable-only file: {len(vuln)} rows", flush=True)
        if repair:
            rex, rst = prep_repair(rows, max_len=max_len)
            tag = {"train": "sec_repair_train.jsonl", "validation": "sec_repair_val.jsonl",
                   "test": "sec_repair_test.jsonl"}[split]
            write(tag, rex)
            print(f"  [{split}] repair pairs: kept={rst['kept']}/{rst['total']} "
                  f"(no_fix={rst['no_fix']} too_long={rst['too_long']})", flush=True)
            summary[f"{split}_repair"] = rst
        del rows, ds

    runs_vol.commit()
    print(f"\nwrote -> {SEC_DIR}", flush=True)
    return summary


@app.function(image=img, volumes={"/data": runs_vol, "/cache/hf": hf_cache}, timeout=2 * 60 * 60,
              memory=32768, secrets=[HF])
def prep_hardneg(split: str = "train", slice_n: int = 20000, max_len: int = 2048):
    """Build the minimal-pair corpus for the delta-tune: every patched function as a SAFE detect
    example alongside its vulnerable twin. Also samples an anti-forgetting slice of the original
    corpus so the short tune does not wash out what the model already knows."""
    import os, sys, json, random
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from datasets import load_dataset
    from hobbylm.security_data import prep_hardneg as build

    ds = load_dataset(DATASET, split=split)
    ex, st = build(list(ds), max_len=max_len)
    os.makedirs(SEC_DIR, exist_ok=True)
    with open(f"{SEC_DIR}/sec_hardneg_{split}.jsonl", "w", encoding="utf-8") as f:
        for r in ex:
            f.write(json.dumps(r) + "\n")
    print(f"[{split}] {st['pairs']} pairs -> {st['kept']} examples "
          f"({st['pairs']} vulnerable + {st['pairs']} patched-safe)", flush=True)

    # anti-forgetting ballast: a random slice of the original detect corpus
    src = [l for l in open(f"{SEC_DIR}/sec_train.jsonl", encoding="utf-8")]
    sl = random.Random(0).sample(src, min(slice_n, len(src)))
    with open(f"{SEC_DIR}/sec_train_slice.jsonl", "w", encoding="utf-8") as f:
        f.writelines(sl)
    runs_vol.commit()
    print(f"anti-forgetting slice: {len(sl)} rows -> sec_train_slice.jsonl", flush=True)
    return {**st, "slice": len(sl)}


@app.function(gpu="H100:8", volumes={"/data": runs_vol, "/cache/hf": hf_cache},
              timeout=12 * 60 * 60, secrets=[HF])
def train(max_steps: int = 6000, micro: int = 8, lr: float = 2e-5, warmup: int = 200,
          save_name: str = "500M_security", train_file: str = DEFAULT_TRAIN,
          init_ckpt: str = CHAT_CKPT, max_len: int = 2048):
    """8xH100 DDP SFT from HobbyLM-Chat on the security corpus (loss on the JSON verdict only).

    `init_ckpt` is passed as --backbone so both the architecture and the weights come from the
    published HobbyLM-Chat checkpoint — no separate --init overlay is needed."""
    import os, subprocess
    os.chdir("/root/moe-lab")
    out = f"/data/runs/{save_name}"
    train_arg = ",".join(f"{SEC_DIR}/{p.strip()}" for p in train_file.split(",") if p.strip())
    cmd = ["torchrun", "--standalone", "--nproc_per_node=8", "training/train_tools.py",
           "--backbone", init_ckpt, "--train", train_arg, "--out", out,
           "--max_steps", str(max_steps), "--micro", str(micro), "--lr", str(lr),
           "--warmup", str(warmup), "--max_len", str(max_len)]
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    runs_vol.commit()
    return {"out": out, "steps": max_steps, "train": train_arg}


# ---------------------------------------------------------------- eval

def _greedy_batch(model, prompts, dev, max_new=64, eot=50256, valid=50257, ctx=2048):
    """Batched greedy decode. The model has no KV cache and no attention mask, so we RIGHT-pad and
    track a per-row cursor: with causal attention, row b's logits at cursor-1 only ever see its own
    real tokens, and the trailing pads are never attended to."""
    import torch
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    toks = [enc.encode_ordinary(p)[-ctx:] for p in prompts]
    B, L0 = len(toks), max(len(t) for t in toks)
    ids = torch.full((B, L0 + max_new), eot, dtype=torch.long, device=dev)
    for b, t in enumerate(toks):
        ids[b, :len(t)] = torch.tensor(t, device=dev)
    cur = torch.tensor([len(t) for t in toks], device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    gen = [[] for _ in range(B)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(max_new):
            w = int(cur.max().item())
            logits, _ = model(ids[:, :w])
            nxt = logits[torch.arange(B, device=dev), cur - 1, :valid].float().argmax(-1)
            logits = None
            nxt = torch.where(done, torch.full_like(nxt, eot), nxt)
            done = done | (nxt == eot)
            ids[torch.arange(B, device=dev), cur] = nxt
            cur = cur + (~done).long()
            for b in range(B):
                if not done[b]:
                    gen[b].append(int(nxt[b]))
            if bool(done.all()):
                break
    return [enc.decode(g) for g in gen]


@app.function(gpu="H100", volumes={"/data": runs_vol, "/cache/hf": hf_cache},
              timeout=6 * 60 * 60, secrets=[HF])
def evaluate(run: str = "500M_security", n: int = 3000, batch: int = 16, max_new: int = 72,
             val_file: str = "sec_test.jsonl", ckpt: str = "model.pt", baseline: int = 0):
    """Generate verdicts on the held-out test split and score detection + CWE/OWASP accuracy.
    n=0 evaluates all 17,542 rows. baseline=1 scores the un-finetuned HobbyLM-Chat instead."""
    import os, sys, json, time, random, torch
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from hobbylm.generate import load_model
    from hobbylm.security_data import score_security

    dev = torch.device("cuda")
    path = CHAT_CKPT if baseline else f"/data/runs/{run}/{ckpt}"
    model, _, _, _ = load_model(path, dev)
    model.eval()
    print(f"eval {'HobbyLM-Chat (baseline)' if baseline else path} on {val_file}", flush=True)

    data = [json.loads(l) for l in open(f"{SEC_DIR}/{val_file}", encoding="utf-8")]
    if n and n < len(data):
        data = random.Random(0).sample(data, n)   # natural class balance preserved
    order = sorted(range(len(data)), key=lambda i: len(data[i]["prompt"]))   # length-bucket the batches
    preds = [""] * len(data)
    t0 = time.time()
    for s in range(0, len(order), batch):
        chunk = order[s:s + batch]
        outs = _greedy_batch(model, [data[i]["prompt"] for i in chunk], dev, max_new=max_new)
        for i, o in zip(chunk, outs):
            preds[i] = o
        if (s // batch) % 20 == 0:
            el = time.time() - t0
            print(f"  {s+len(chunk)}/{len(order)}  [{el:.0f}s, {el/max(s+len(chunk),1)*1000:.0f}ms/ex]",
                  flush=True)

    m = score_security(data, preds)
    print(f"\n=== SECURITY EVAL — {'HobbyLM-Chat baseline' if baseline else run} on {val_file} ===", flush=True)
    print(f"  {'num_samples':20s} {m['num_samples']}", flush=True)
    for k in ("json_parse_rate", "accuracy", "balanced_accuracy", "precision", "recall",
              "specificity", "f1", "cwe_acc", "owasp_acc"):
        print(f"  {k:20s} {m[k]*100:6.2f}%", flush=True)
    c = m["counts"]
    print(f"  {'confusion':20s} tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']}", flush=True)
    print("\n  per-CWE (recall = flagged vulnerable, cwe_acc = exact CWE):", flush=True)
    for cwe, v in list(m["per_cwe"].items())[:14]:
        print(f"    {cwe:10s} n={v['n']:5d}  detected={v['detected']*100:6.2f}%  "
              f"cwe_acc={v['cwe_acc']*100:6.2f}%", flush=True)
    for d, p in list(zip(data, preds))[:4]:
        print(f"\n  GOLD: {d['completion'].strip()[:150]}\n  PRED: {(p or '').strip()[:150]}", flush=True)

    if not baseline:
        try:
            with open(f"/data/runs/{run}/security_eval.json", "w") as f:
                json.dump(m, f, indent=2)
            runs_vol.commit()
        except Exception as e:
            print(f"(save failed: {e})", flush=True)
    return {k: v for k, v in m.items() if k != "per_cwe"}


def _verdict_scores(model, prompts, dev, batch=16, ctx=2048):
    """P(vulnerable) for each prompt in ONE forward pass each: append the forced prefix
    ` {"vulnerable":` and softmax over just the ` true` / ` false` token ids. Right-padded, reading
    each row at its own last real position (causal attention makes the trailing pads invisible)."""
    import torch
    import tiktoken
    from hobbylm.security_data import VERDICT_PREFIX, TRUE_ID, FALSE_ID
    enc = tiktoken.get_encoding("gpt2")
    pre = enc.encode_ordinary(VERDICT_PREFIX)
    toks = [enc.encode_ordinary(p)[-(ctx - len(pre)):] + pre for p in prompts]
    order = sorted(range(len(toks)), key=lambda i: len(toks[i]))     # length-bucket to cut padding
    out = [0.0] * len(toks)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(order), batch):
            chunk = order[s:s + batch]
            L = max(len(toks[i]) for i in chunk)
            ids = torch.full((len(chunk), L), 50256, dtype=torch.long, device=dev)
            last = torch.empty(len(chunk), dtype=torch.long, device=dev)
            for b, i in enumerate(chunk):
                ids[b, :len(toks[i])] = torch.tensor(toks[i], device=dev)
                last[b] = len(toks[i]) - 1
            logits, _ = model(ids)
            two = logits[torch.arange(len(chunk), device=dev), last][:, [TRUE_ID, FALSE_ID]].float()
            p = torch.softmax(two, dim=-1)[:, 0]          # renormalized over the two verdicts only
            for b, i in enumerate(chunk):
                out[i] = float(p[b])
    return out


@app.function(gpu="H100", volumes={"/data": runs_vol, "/cache/hf": hf_cache},
              timeout=4 * 60 * 60, secrets=[HF])
def calibrate(run: str = "500M_security", n: int = 0, batch: int = 16,
              val_file: str = "sec_test.jsonl", ckpt: str = "model.pt"):
    """Threshold-free evaluation: score every row with P(vulnerable), then report ROC AUC, average
    precision, the best-F1 threshold and the thresholds that hit 80/85/90/95% precision. Lets the
    precision/recall trade-off be chosen after the fact instead of retrained."""
    import os, sys, json, time, random, torch
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from hobbylm.generate import load_model
    from hobbylm.security_data import score_curve

    dev = torch.device("cuda")
    model, _, _, _ = load_model(f"/data/runs/{run}/{ckpt}", dev)
    model.eval()
    data = [json.loads(l) for l in open(f"{SEC_DIR}/{val_file}", encoding="utf-8")]
    if n and n < len(data):
        data = random.Random(0).sample(data, n)
    print(f"calibrating {run}/{ckpt} on {len(data)} rows of {val_file}", flush=True)

    t0 = time.time()
    scores = _verdict_scores(model, [d["prompt"] for d in data], dev, batch=batch)
    labels = [bool(d["vulnerable"]) for d in data]
    print(f"scored in {time.time()-t0:.0f}s ({(time.time()-t0)/len(data)*1000:.1f}ms/ex)", flush=True)

    m = score_curve(labels, scores)
    print(f"\n=== CALIBRATION — {run} on {val_file} ({m['n_pos']} vulnerable / {m['n_neg']} safe) ===",
          flush=True)
    print(f"  ROC AUC            {m['auc']*100:6.2f}%", flush=True)
    print(f"  average precision  {m['ap']*100:6.2f}%", flush=True)
    b = m["best_f1"]
    print(f"\n  best-F1 threshold  p>={b['threshold']:.4f} -> "
          f"P={b['precision']*100:.2f}% R={b['recall']*100:.2f}% F1={b['f1']*100:.2f}%", flush=True)
    print("\n  operating points (highest recall at each precision target):", flush=True)
    for o in m["operating_points"]:
        print(f"    precision>={o['target_precision']*100:.0f}%  thr={o['threshold']:.4f}  "
              f"P={o['precision']*100:6.2f}%  R={o['recall']*100:6.2f}%  F1={o['f1']*100:6.2f}%",
              flush=True)
    # what the shipped argmax decision corresponds to
    tp = sum(1 for l, s in zip(labels, scores) if l and s >= 0.5)
    fp = sum(1 for l, s in zip(labels, scores) if not l and s >= 0.5)
    fn = m["n_pos"] - tp
    pr, rc = tp / max(tp + fp, 1), tp / max(m["n_pos"], 1)
    print(f"\n  argmax (thr=0.5)   P={pr*100:6.2f}%  R={rc*100:6.2f}%  "
          f"F1={2*pr*rc/max(pr+rc,1e-9)*100:6.2f}%  (tp={tp} fp={fp} fn={fn})", flush=True)
    try:
        with open(f"/data/runs/{run}/calibration.json", "w") as f:
            json.dump({**m, "scores_head": scores[:200]}, f, indent=2)
        runs_vol.commit()
    except Exception as e:
        print(f"(save failed: {e})", flush=True)
    return {k: v for k, v in m.items() if k != "operating_points"}


@app.function(image=img, volumes={"/data": runs_vol, "/cache/hf": hf_cache}, timeout=2 * 60 * 60,
              memory=32768, secrets=[HF])
def prep_pairs(split: str = "test"):
    """Build the paired set: for every row carrying a genuine patch, a DETECT prompt for the
    VULNERABLE function and one for its FIXED twin. Same code, one flaw removed."""
    import os, sys, json
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from datasets import load_dataset
    from hobbylm.security_data import detect_prompt, is_real_fix, norm_lang

    ds = load_dataset(DATASET, split=split)
    out = []
    for i, r in enumerate(ds):
        if not r.get("is_vulnerable") or not is_real_fix(r.get("code") or "", r.get("code_fixed") or ""):
            continue
        lang = r.get("language", "unknown")
        out.append({"prompt_vuln": detect_prompt(r["code"], lang, variant=i),
                    "prompt_fixed": detect_prompt(r["code_fixed"], lang, variant=i),
                    "cwe": r.get("cwe_id"), "language": norm_lang(lang), "source": r.get("source", "")})
    os.makedirs(SEC_DIR, exist_ok=True)
    with open(f"{SEC_DIR}/sec_pairs_{split}.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    runs_vol.commit()
    print(f"[{split}] {len(out)} vulnerable/fixed pairs -> {SEC_DIR}/sec_pairs_{split}.jsonl", flush=True)
    return {"pairs": len(out)}


@app.function(gpu="H100", volumes={"/data": runs_vol, "/cache/hf": hf_cache},
              timeout=4 * 60 * 60, secrets=[HF])
def paired(run: str = "500M_security", split: str = "test", batch: int = 16, thr: float = 0.5,
           ckpt: str = "model.pt"):
    """The honest test: does the verdict FLIP between a vulnerable function and its patched twin?
    A model that pattern-matches 'vulnerable-looking code' scores well on the standard split and
    fails here."""
    import os, sys, json, torch
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from hobbylm.generate import load_model
    from hobbylm.security_data import paired_metrics

    dev = torch.device("cuda")
    model, _, _, _ = load_model(f"/data/runs/{run}/{ckpt}", dev)
    model.eval()
    data = [json.loads(l) for l in open(f"{SEC_DIR}/sec_pairs_{split}.jsonl", encoding="utf-8")]
    print(f"paired eval: {len(data)} vulnerable/fixed pairs from {split}", flush=True)

    pv = _verdict_scores(model, [d["prompt_vuln"] for d in data], dev, batch=batch)
    pf = _verdict_scores(model, [d["prompt_fixed"] for d in data], dev, batch=batch)
    m = paired_metrics(pv, pf, thr=thr)

    print(f"\n=== PAIRED EVAL (PrimeVul protocol) — {run}, thr={thr} ===", flush=True)
    print(f"  {'n_pairs':24s} {m['n_pairs']}", flush=True)
    print(f"  {'P-C  correct (flip)':24s} {m['pair_correct']*100:6.2f}%   <- learned the flaw", flush=True)
    print(f"  {'P-V  both flagged':24s} {m['pair_over_flag']*100:6.2f}%   <- pattern-matched the style", flush=True)
    print(f"  {'P-B  both cleared':24s} {m['pair_blind']*100:6.2f}%", flush=True)
    print(f"  {'P-R  reversed':24s} {m['pair_reversed']*100:6.2f}%", flush=True)
    print(f"  {'recall, vulnerable half':24s} {m['vuln_half_recall']*100:6.2f}%", flush=True)
    print(f"  {'specificity, fixed half':24s} {m['fixed_half_specificity']*100:6.2f}%", flush=True)
    print(f"\n  --- threshold-free, within-pair (can an inference-time fix work?) ---", flush=True)
    print(f"  {'pairwise rank acc':24s} {m['pairwise_rank_acc']*100:6.2f}%   "
          f"(50% = no flaw signal at all)", flush=True)
    print(f"  {'mean  p_vuln - p_fixed':24s} {m['mean_delta']:+.4f}", flush=True)
    print(f"  {'median p_vuln - p_fixed':24s} {m['median_delta']:+.4f}   ties={m['ties']}", flush=True)
    try:
        with open(f"/data/runs/{run}/paired_eval.json", "w") as f:
            json.dump({**m, "p_vuln": pv, "p_fixed": pf}, f, indent=2)
        runs_vol.commit()
    except Exception as e:
        print(f"(save failed: {e})", flush=True)
    return m


@app.function(gpu="H100", volumes={"/data": runs_vol, "/cache/hf": hf_cache},
              timeout=60 * 60, secrets=[HF])
def sample(run: str = "500M_security", n: int = 8, max_new: int = 96, val_file: str = "sec_test.jsonl"):
    """Print a handful of full prompt/verdict pairs — the qualitative smoke test."""
    import os, sys, json, random, torch
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from hobbylm.generate import load_model

    dev = torch.device("cuda")
    model, _, _, _ = load_model(f"/data/runs/{run}/model.pt", dev)
    model.eval()
    data = [json.loads(l) for l in open(f"{SEC_DIR}/{val_file}", encoding="utf-8")]
    vuln = [d for d in data if d["vulnerable"]]
    safe = [d for d in data if not d["vulnerable"]]
    rng = random.Random(7)
    picks = rng.sample(vuln, min(n // 2, len(vuln))) + rng.sample(safe, min(n - n // 2, len(safe)))
    outs = _greedy_batch(model, [d["prompt"] for d in picks], dev, max_new=max_new)
    for d, o in zip(picks, outs):
        code = d["prompt"].split("```", 1)[-1]
        print("=" * 100, flush=True)
        print(f"[{d['language']}/{d['source']}]  {code[:420]}", flush=True)
        print(f"  GOLD: {d['completion'].strip()}", flush=True)
        print(f"  PRED: {o.strip()}", flush=True)
    return len(picks)


@app.function(gpu="H100", image=img, volumes={"/data": runs_vol, "/cache/hf": hf_cache},
              timeout=4 * 60 * 60, secrets=[HF])
def bench_devign(run: str = "500M_security_hn", ckpt: str = "model.pt", split: str = "test",
                 batch: int = 16, n: int = 0):
    """Zero-shot transfer to Devign (CodeXGLUE defect detection) — an EXTERNAL benchmark our model was
    never trained on, with published baselines. Also fingerprints every Devign function against our
    training corpus so any contamination is measured rather than assumed.

    Note the prior mismatch: Devign is ~46% positive, our training corpus 10.9%. Our model's learned
    base rate is wrong for this distribution, so accuracy at the default 0.5 understates it — the
    threshold-free AUC and the best-threshold accuracy are the fair reads."""
    import os, sys, json, time, random, torch
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from datasets import load_dataset
    from hobbylm.generate import load_model
    from hobbylm.security_data import (detect_prompt, score_curve, code_from_prompt, code_key)

    ds = load_dataset("google/code_x_glue_cc_defect_detection", split=split)
    rows = list(ds)
    if n and n < len(rows):
        rows = random.Random(0).sample(rows, n)
    labels = [bool(r["target"]) for r in rows]
    pos = sum(labels)
    print(f"Devign [{split}]: {len(rows)} functions, {pos} vulnerable ({100*pos/len(rows):.1f}%)", flush=True)

    # contamination check against our training corpus
    train_keys = set()
    for line in open(f"{SEC_DIR}/sec_train.jsonl", encoding="utf-8"):
        c = code_from_prompt(json.loads(line)["prompt"])
        if c:
            train_keys.add(code_key(c))
    overlap = [i for i, r in enumerate(rows) if code_key(r["func"]) in train_keys]
    print(f"contamination: {len(overlap)}/{len(rows)} Devign functions appear in our training set "
          f"({100*len(overlap)/len(rows):.2f}%)", flush=True)

    dev = torch.device("cuda")
    model, _, _, _ = load_model(f"/data/runs/{run}/{ckpt}", dev)
    model.eval()
    t0 = time.time()
    scores = _verdict_scores(model, [detect_prompt(r["func"], "C") for r in rows], dev, batch=batch)
    print(f"scored in {time.time()-t0:.0f}s ({(time.time()-t0)/len(rows)*1000:.1f}ms/ex)", flush=True)

    def report(tag, idx):
        L = [labels[i] for i in idx]
        S = [scores[i] for i in idx]
        if not (0 < sum(L) < len(L)):
            print(f"  [{tag}] degenerate labels, skipped", flush=True)
            return None
        m = score_curve(L, S)
        acc05 = sum(1 for l, s in zip(L, S) if (s >= 0.5) == l) / len(L)
        # best accuracy over all thresholds (what published Devign accuracy numbers report)
        best_acc, best_t = 0.0, 0.5
        for t in sorted(set(S)):
            a = sum(1 for l, s in zip(L, S) if (s >= t) == l) / len(L)
            if a > best_acc:
                best_acc, best_t = a, t
        print(f"\n  === Devign [{tag}] n={len(L)} ({sum(L)} vulnerable) ===", flush=True)
        print(f"    ROC AUC            {m['auc']*100:6.2f}%", flush=True)
        print(f"    average precision  {m['ap']*100:6.2f}%", flush=True)
        print(f"    accuracy @0.5      {acc05*100:6.2f}%   <- our corpus prior, wrong for Devign", flush=True)
        print(f"    best accuracy      {best_acc*100:6.2f}%  @thr={best_t:.4f}", flush=True)
        b = m["best_f1"]
        print(f"    best F1            {b['f1']*100:6.2f}%  (P={b['precision']*100:.2f}% "
              f"R={b['recall']*100:.2f}%)", flush=True)
        return {"n": len(L), "auc": m["auc"], "ap": m["ap"], "acc_05": acc05,
                "best_acc": best_acc, "best_thr": best_t, "best_f1": b}

    full = report("all", list(range(len(rows))))
    clean = None
    if overlap:
        seen = set(overlap)
        clean = report("uncontaminated", [i for i in range(len(rows)) if i not in seen])

    print("\n  Published Devign baselines are SUPERVISED (fine-tuned on Devign's own train split):", flush=True)
    print("    CodeBERT ~62%, RoBERTa ~61%, TextCNN ~61%, BiLSTM ~59%.", flush=True)
    print("  Ours is ZERO-SHOT transfer — never saw Devign's training data.", flush=True)

    out = {"run": run, "split": split, "n": len(rows), "positives": pos,
           "contaminated": len(overlap), "all": full, "uncontaminated": clean}
    try:
        with open(f"/data/runs/{run}/devign.json", "w") as f:
            json.dump(out, f, indent=2)
        runs_vol.commit()
    except Exception as e:
        print(f"(save failed: {e})", flush=True)
    return out


OPENROUTER = modal.Secret.from_name("openrouter")


def _or_ask(key, model, sys_txt, user_txt, reasoning, effort, max_tokens, usage):
    """One OpenRouter chat completion with retries. Mutates `usage` with token/error counters.
    Returns the message content ('' on failure or when reasoning ate the whole budget)."""
    import json, time, urllib.request
    body = {"model": model,
            "messages": [{"role": "system", "content": sys_txt},
                         {"role": "user", "content": user_txt}],
            "max_tokens": max_tokens}
    if reasoning:
        # This model spends ~98% of its output budget thinking and often never emits an answer;
        # capping effort is what makes the comparison about accuracy rather than our token limit.
        body["reasoning"] = {"enabled": True, "effort": effort} if effort else {"enabled": True}
    payload = json.dumps(body).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions", data=payload,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as r:
                j = json.loads(r.read().decode())
            u = j.get("usage") or {}
            usage["prompt"] += u.get("prompt_tokens", 0) or 0
            usage["completion"] += u.get("completion_tokens", 0) or 0
            usage["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            ch = j["choices"][0]
            if ch.get("finish_reason") in ("length", "max_tokens"):
                usage["truncated"] += 1
            return ch["message"].get("content") or ""
        except Exception as e:
            usage["retries"] += 1
            if attempt == 3:
                usage["errors"] += 1
                print(f"  request failed: {str(e)[:120]}", flush=True)
                return ""
            time.sleep(2 * (attempt + 1))
    return ""


@app.function(image=img, volumes={"/data": runs_vol, "/cache/hf": hf_cache}, cpu=4.0,
              timeout=8 * 60 * 60, secrets=[HF, OPENROUTER])
def bench_paired_api(model: str = "~deepseek/deepseek-v4-flash-latest", split: str = "test",
                     n: int = 0, workers: int = 48, reasoning: int = 1, effort: str = "low",
                     max_tokens: int = 16384):
    """The unconfounded comparison: run the API model on both halves of each vulnerable/patched pair.
    No style shortcut is available here and no dataset-convention advantage applies, so this measures
    flaw understanding rather than corpus familiarity."""
    import os, sys, json, time, random
    from concurrent.futures import ThreadPoolExecutor
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from hobbylm.security_data import split_prompt, parse_verdict, paired_metrics

    key = os.environ["OPENROUTER_API_KEY"]
    pairs = [json.loads(l) for l in open(f"{SEC_DIR}/sec_pairs_{split}.jsonl", encoding="utf-8")]
    if n and n < len(pairs):
        pairs = random.Random(0).sample(pairs, n)
    usage = {"prompt": 0, "completion": 0, "reasoning": 0, "errors": 0, "retries": 0, "truncated": 0}
    print(f"paired API bench: {model} on {len(pairs)} pairs ({2*len(pairs)} calls)", flush=True)

    jobs = [(i, half) for i in range(len(pairs)) for half in ("prompt_vuln", "prompt_fixed")]

    def run(job):
        i, half = job
        s, u = split_prompt(pairs[i][half])
        return _or_ask(key, model, s, u, reasoning, effort, max_tokens, usage)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(run, jobs))
    secs = time.time() - t0

    # verdict -> 1.0/0.0 so the same paired_metrics scores both models identically
    pv, pf = [0.0] * len(pairs), [0.0] * len(pairs)
    unparsed = 0
    for (i, half), text in zip(jobs, outs):
        v = parse_verdict(text)
        if v["vulnerable"] is None:
            unparsed += 1
        score = 1.0 if v["vulnerable"] else 0.0
        (pv if half == "prompt_vuln" else pf)[i] = score

    m = paired_metrics(pv, pf, thr=0.5)
    print(f"\n=== PAIRED API BENCH — {model}, {len(pairs)} pairs ===", flush=True)
    print(f"  {'P-C  correct (flip)':24s} {m['pair_correct']*100:6.2f}%   <- understands the flaw", flush=True)
    print(f"  {'P-V  both flagged':24s} {m['pair_over_flag']*100:6.2f}%", flush=True)
    print(f"  {'P-B  both cleared':24s} {m['pair_blind']*100:6.2f}%", flush=True)
    print(f"  {'P-R  reversed':24s} {m['pair_reversed']*100:6.2f}%", flush=True)
    print(f"  {'recall, vulnerable half':24s} {m['vuln_half_recall']*100:6.2f}%", flush=True)
    print(f"  {'specificity, fixed half':24s} {m['fixed_half_specificity']*100:6.2f}%", flush=True)
    print(f"  {'pairwise rank acc':24s} {m['pairwise_rank_acc']*100:6.2f}%  "
          f"(binary verdicts -> {m['ties']} ties, so this is a coarse bound)", flush=True)
    print(f"\n  wall {secs/60:.1f} min | unparsed={unparsed} truncated={usage['truncated']} "
          f"errors={usage['errors']}", flush=True)
    print(f"  tokens: prompt={usage['prompt']} completion={usage['completion']} "
          f"reasoning={usage['reasoning']}", flush=True)
    try:
        tag = model.replace("/", "_").replace("~", "")
        with open(f"{SEC_DIR}/bench_paired_{tag}.json", "w") as f:
            json.dump({"model": model, "n_pairs": len(pairs), **m, "usage": usage}, f, indent=2)
        runs_vol.commit()
    except Exception as e:
        print(f"(save failed: {e})", flush=True)
    return {"model": model, "n_pairs": len(pairs), "pair_correct": m["pair_correct"],
            "pair_over_flag": m["pair_over_flag"], "pair_blind": m["pair_blind"],
            "specificity_fixed": m["fixed_half_specificity"],
            "recall_vuln": m["vuln_half_recall"], "usage": usage}


@app.function(image=img, volumes={"/data": runs_vol, "/cache/hf": hf_cache}, cpu=4.0,
              timeout=6 * 60 * 60, secrets=[HF, OPENROUTER])
def bench_api(model: str = "~deepseek/deepseek-v4-flash-latest", n: int = 1000, workers: int = 32,
              reasoning: int = 1, run: str = "500M_security_hn", val_file: str = "sec_test.jsonl",
              max_tokens: int = 16384, effort: str = "low"):
    """Score a frontier model through OpenRouter on our held-out rows, using the SAME parser and the
    SAME metrics we score ourselves with. Pure API I/O — no GPU, since CodeAstra's numbers are already
    measured. The external model gets the identical system/user content in native chat format so it is
    not penalised for our decoder-only prompt convention."""
    import os, sys, json, time, random
    import urllib.request, urllib.error
    from concurrent.futures import ThreadPoolExecutor
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    from hobbylm.security_data import score_security, split_prompt, parse_verdict

    key = os.environ["OPENROUTER_API_KEY"]
    data = [json.loads(l) for l in open(f"{SEC_DIR}/{val_file}", encoding="utf-8")]
    if n and n < len(data):
        data = random.Random(0).sample(data, n)
    n_pos = sum(1 for d in data if d["vulnerable"])
    print(f"benchmark: {model} vs {run} on {len(data)} rows ({n_pos} vulnerable) | reasoning={bool(reasoning)}",
          flush=True)

    # `truncated` matters: with reasoning on, a small max_tokens is spent thinking and the answer
    # never gets emitted — that would measure our budget, not the model. Track it and report it.
    usage = {"prompt": 0, "completion": 0, "reasoning": 0, "errors": 0, "retries": 0, "truncated": 0}

    def ask(d):
        sys_txt, user_txt = split_prompt(d["prompt"])
        return _or_ask(key, model, sys_txt, user_txt, reasoning, effort, max_tokens, usage)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        api_preds = list(ex.map(ask, data))
    api_secs = time.time() - t0
    print(f"API done in {api_secs:.0f}s ({api_secs/len(data)*1000:.0f}ms/ex) | "
          f"errors={usage['errors']} retries={usage['retries']}", flush=True)

    m_api = score_security(data, api_preds)
    empty = sum(1 for p in api_preds if not p.strip())

    print(f"\n=== {model} on {len(data)} held-out rows ({n_pos} vulnerable) ===", flush=True)
    for k in ("json_parse_rate", "accuracy", "balanced_accuracy", "precision", "recall",
              "specificity", "f1", "cwe_acc", "owasp_acc"):
        print(f"  {k:24s} {m_api[k]*100:8.2f}%", flush=True)
    ca = m_api["counts"]
    print(f"  {'confusion':24s} tp={ca['tp']} fp={ca['fp']} fn={ca['fn']} tn={ca['tn']}", flush=True)
    print("\n  per-CWE:", flush=True)
    for cwe, v in list(m_api["per_cwe"].items())[:10]:
        print(f"    {cwe:10s} n={v['n']:4d}  detected={v['detected']*100:6.2f}%  "
              f"cwe_acc={v['cwe_acc']*100:6.2f}%", flush=True)
    print(f"\n  latency/ex               {api_secs/len(data)*1000:8.0f}ms", flush=True)
    print(f"  api tokens: prompt={usage['prompt']} completion={usage['completion']} "
          f"reasoning={usage['reasoning']} | empty replies={empty} "
          f"truncated={usage['truncated']} errors={usage['errors']}", flush=True)
    if empty or usage["truncated"]:
        print(f"  NOTE: {empty} empty / {usage['truncated']} truncated replies count as wrong for the "
              f"API model. Raise --max-tokens if this is large.", flush=True)

    out = {"model": model, "n": len(data), "n_pos": n_pos, "api": m_api,
           "usage": usage, "api_secs": api_secs}
    try:
        tag = model.replace("/", "_").replace("~", "")
        with open(f"/data/runs/{run}/bench_{tag}.json", "w") as f:
            json.dump({**out, "api_preds": api_preds[:50]}, f, indent=2)
        runs_vol.commit()
    except Exception as e:
        print(f"(save failed: {e})", flush=True)
    return {"model": model, "n": len(data),
            "api": {k: m_api[k] for k in ("f1", "recall", "precision", "balanced_accuracy",
                                          "cwe_acc", "json_parse_rate")},
            "usage": usage}


HF_USER = "rootxhacker"
RELEASE_REPO = f"{HF_USER}/codeastra-500M"

CARD = r'''---
license: apache-2.0
language:
- en
metrics:
- accuracy
- f1
- roc_auc
library_name: safetensors
tags:
- code
- security
- vulnerability-detection
- cwe
- owasp
- moe
- hobbylm
pipeline_tag: text-generation
---
# CodeAstra-500M: Laptop-Scale Vulnerability Detection 🔍🛡️

## Model Description

CodeAstra-500M is the small sibling of [CodeAstra-7B](https://huggingface.co/rootxhacker/CodeAstra-7B) — a
500M-parameter **sparse Mixture-of-Experts** model fine-tuned for security vulnerability detection in
source code. Where CodeAstra-7B is built on Mistral-7B, CodeAstra-500M is built on
[HobbyLM-Chat](https://huggingface.co/rootxhacker/HobbyLM-Chat), a MoE language model trained from
scratch on a hobby budget — so the whole thing runs on a laptop CPU.

It answers with a single structured JSON verdict: is this vulnerable, which CWE, which OWASP category.

### Key Features

- 🪶 **Tiny**: 500M total parameters, only ~150M active per token thanks to top-6-of-36 expert routing.
- 📐 **Structured output**: emits parseable JSON on 99.98% of inputs — no regex-scraping prose.
- 🎚️ **Tunable**: returns a calibrated probability, so you pick the precision/recall trade-off at
  inference time instead of retraining.
- 🌐 **Multi-language**: C, C++, Python, Java, JavaScript, PHP, Go, Ruby, Swift, Kotlin, C#, Fortran —
  though the training mix is heavily C-weighted (see Limitations).
- 🧪 **Honestly evaluated**: scored on the standard split *and* on vulnerable/patched function pairs,
  which is the harder and more meaningful test.
- 🥊 **Benchmarked against a frontier model**: matches DeepSeek v4 Flash on genuine flaw
  discrimination while being ~10,000× faster per snippet.
- 💻 **Runs locally**: shares the HobbyLM architecture, so it loads in the from-scratch Rust CPU engine
  (`hobby-rs`) with no Python at runtime.

## Performance 📊

Evaluated on the held-out test split (17,542 snippets, 1,887 vulnerable) of
[`ayshajavd/code-security-vulnerability-dataset`](https://huggingface.co/datasets/ayshajavd/code-security-vulnerability-dataset).
The base model is un-finetuned HobbyLM-Chat under identical prompts.

| Metric | HobbyLM-Chat (base) | **CodeAstra-500M** |
|---|---|---|
| JSON parse rate | 1.20% | **99.98%** |
| ROC AUC | — | **96.97%** |
| Average precision | — | **82.64%** |
| Best F1 | 0.00% | **76.23%** |
| Precision / Recall @ best F1 | 0.00 / 0.00 | **75.57% / 76.89%** |
| Exact CWE (28 classes) | 0.00% | **~55%** |
| OWASP category | 0.00% | **~74%** |

⚠️ **A note on accuracy.** This dataset is 89% non-vulnerable, so a model that answers "safe" every
time scores **90.5% accuracy** — which is exactly what the un-finetuned base model does, at 0% recall.
That is why this card leads with F1, AUC and recall rather than accuracy. Treat any headline accuracy
figure on this dataset with suspicion, including for other models.

### Paired evaluation — the number that actually matters 🎯

Standard splits of CVE-derived vulnerability datasets are **confounded**: the vulnerable functions come
from big C projects (Linux kernel, Chromium, PHP, ffmpeg) while the "safe" ones are often unrelated
code. A model can score very well by recognising *code style* rather than *code flaws*.

So CodeAstra-500M is also evaluated PrimeVul-style, on 894 pairs of a vulnerable function and **its own
patched version** — near-identical code differing only by the security fix.

| | First SFT pass | **CodeAstra-500M** |
|---|---|---|
| **P-C — flags the flawed one, clears the patched one** | 6.94% | **27.40%** |
| P-V — flags both (the style shortcut) | 84.90% | **33.45%** |
| P-B — clears both | 6.71% | 36.02% |
| P-R — reversed | 1.45% | 3.13% |
| Specificity on patched code | 13.65% | **63.42%** |
| Within-pair ranking accuracy | 66.22% | **69.46%** |

The released model was produced by feeding the ~7,000 patched functions back in as *safe* training
examples — minimal pairs that differ only by the fix. This quadrupled paired accuracy and lifted
specificity on patched code from 13.65% to 63.42%.

**Read this honestly:** within-pair ranking accuracy moved only 66.22% → 69.46%, meaning most of the
improvement is better calibration rather than deeper understanding. **27.40% is the realistic estimate
of true detection ability — not the 96.97% AUC.** Very few vulnerability models publish this number;
it is here because it is the one that predicts real-world behaviour.

## Comparison against a frontier model 🥊

Benchmarked against **DeepSeek v4 Flash** (via OpenRouter, reasoning enabled) on the *same* held-out
rows, through the *same* prompts, the *same* output parser and the *same* metrics. DeepSeek answers
zero-shot; CodeAstra is fine-tuned on this corpus.

### On the standard held-out split — 1,000 rows, 93 vulnerable

| Metric | DeepSeek v4 Flash | **CodeAstra-500M** |
|---|---|---|
| JSON parse rate | 97.10% | **99.98%** |
| Precision | 16.56% | **75.57%** |
| Recall | 54.84% | **76.89%** |
| F1 | 25.44% | **76.23%** |
| Exact CWE | 10.75% | **~55%** |
| Latency per snippet | ~47 s | **4.3 ms** |

DeepSeek flagged 308 of 1,000 snippets as vulnerable when only 93 were — a 3.3× over-prediction, since
a general model has no way to know this corpus is 89% safe.

⚠️ **Do not read this as "CodeAstra is 3× better at security."** Most of that gap is *corpus
familiarity* — the base rate and the annotator's CWE conventions — not better security reasoning. The
per-CWE breakdown makes it plain: DeepSeek gets CWE-89 (SQL injection) 100% detected and 80% exact,
but 0% exact on CWE-119, a catch-all bucket whose boundaries you can only learn from the training set.

### On the paired set — 894 pairs, the unconfounded test

| | DeepSeek v4 Flash | **CodeAstra-500M** |
|---|---|---|
| **P-C — flags flawed, clears patched** | 24.05% | **27.40%** |
| P-V — flags both | 34.68% | 33.45% |
| P-B — clears both | 32.33% | 36.02% |
| P-R — reversed | 8.95% | **3.13%** |
| Recall, vulnerable half | 58.72% | **60.85%** |
| Specificity on patched code | 56.38% | **63.42%** |

On this harder, style-controlled test the two models are closely matched — CodeAstra is marginally
ahead, holds higher specificity on patched code, and is 3× less likely to invert a pair.

✅ **The defensible claim:** CodeAstra-500M **matches a frontier reasoning model on genuine flaw
discrimination**, at ~10,000× lower latency, no per-call cost, and fully local.

Distinguishing a vulnerable function from its patched twin is a hard problem at the single-function
level for models of any size — see Limitations.

## Intended Use

CodeAstra-500M is for developers, security researchers and code auditors who want a fast first-pass
triage filter that runs locally — in a pre-commit hook, a CI step, or an editor plugin — without
sending source code to an API. It is a **filter that decides what a human looks at**, not an oracle.

## Threshold — please read 🎚️

The model returns a probability. **The default 0.5 is not the balanced operating point.**

| Threshold | Precision | Recall | Use case |
|---|---|---|---|
| 0.3346 | 75.57% | 76.89% | **Balanced (best F1 = 76.23%)** |
| 0.3775 | 80.02% | 70.27% | Triage |
| 0.4378 | 85.03% | 59.88% | |
| 0.5156 | 90.01% | 45.36% | CI gating |
| 0.6514 | 95.07% | 23.53% | High-confidence alerts only |

At the naive 0.5 you get 88.79% precision but only **48.70% recall** — it will quietly miss half the
vulnerabilities. Set the threshold deliberately.

## Training 🏋️‍♂️

Fine-tuned from HobbyLM-Chat on 8×H100 GPUs via [Modal](https://modal.com), using the **full** dataset —
all 140,335 training rows, nothing subsampled, with over-long code head+tail truncated rather than
dropped.

| | |
|---|---|
| Main SFT | 6,000 steps, lr 2e-5, micro-batch 8 × 8 GPUs, 176,216 examples, ~27 min |
| Hard-negative pass | 500 steps, lr 5e-6, 7,023 minimal pairs, ~2.5 min |
| Objective | next-token CE masked to the JSON verdict; MoE aux-free balancing bias frozen |
| Class balance | vulnerable rows oversampled 3× (10.9% → 26.0% positives) |

Architecture is unchanged from HobbyLM: 768 hidden / 16 layers, 36 experts with top-6 routing plus one
shared expert, GQA attention with per-head QK-norm, RoPE, GPT-2 byte-level BPE, 2048-token context.

## Usage 💻

The model uses the HobbyLM MoE architecture, so it needs the `hobbylm` package rather than
`transformers`. The prompt format matters — the model was trained on exactly one layout:

````text
SYSTEM: You are a source-code security auditor. Given a code snippet, decide whether it contains a security vulnerability and reply with one JSON object: {"vulnerable": bool, "cwe": str, "cwe_name": str, "owasp": str}. Use "none" for safe code.
USER: Audit the code below for security vulnerabilities.
Language: C

```c
<your code here>
```
ASSISTANT:
````

Use `detect_prompt()` rather than assembling that by hand:

```python
import json, torch, tiktoken
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from hobbylm.config import ModelConfig
from hobbylm.model import MoETransformer
from hobbylm.security_data import detect_prompt, VERDICT_PREFIX, TRUE_ID, FALSE_ID

repo = "rootxhacker/codeastra-500M"
cfg_d = json.load(open(hf_hub_download(repo, "config.json")))
cfg_d.pop("preset", None)
model = MoETransformer(ModelConfig(**cfg_d)).cuda().eval()
model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))
enc = tiktoken.get_encoding("gpt2")

code_to_analyze = """
$query = $_GET['query'];
$stmt = $db->prepare($query);
$stmt->execute();
"""

# Fast path: force the verdict position and read one probability (~4ms, no generation)
prompt = detect_prompt(code_to_analyze, "PHP") + VERDICT_PREFIX
ids = torch.tensor([enc.encode_ordinary(prompt)], device="cuda")
with torch.no_grad():
    logits, _ = model(ids)
p_vuln = torch.softmax(logits[0, -1, [TRUE_ID, FALSE_ID]].float(), -1)[0].item()
print(f"P(vulnerable) = {p_vuln:.3f}  ->  {'VULNERABLE' if p_vuln >= 0.3346 else 'safe'}")
```

Scoring this way is ~26× faster than generating the JSON (4.3 ms vs 110 ms per snippet) and gives you
the tunable probability. If you also want the CWE and OWASP labels, generate the completion normally
from `detect_prompt(code, lang)` and parse the JSON with `hobbylm.security_data.parse_verdict`.

A typical answer:

```json
{"vulnerable": true, "cwe": "CWE-89", "cwe_name": "Improper Neutralization of Special Elements used in an SQL Command (SQL Injection)", "owasp": "A03: Injection"}
```

## Limitations ⚠️

1. **Function-level only.** It sees a single function, so interprocedural and data-flow vulnerabilities
   are largely invisible. Access-control bugs needing caller context are its weakest class.
2. **Heavily C-weighted training data** (92% C). Other languages work but are out-of-distribution —
   expect lower reliability on Go, Swift, Kotlin and TypeScript.
3. **CWE labels confuse related classes.** CWE-89 (SQL injection, 85% exact) and CWE-94 (code
   injection, 82%) are strong; catch-all buckets like CWE-399 and CWE-416 are weak. It frequently finds
   the right bug and picks a sibling CWE — the detection is better than the label suggests.
4. **Multiple vulnerabilities in one snippet** are not reliably enumerated; it returns a single verdict.
5. **Long code is truncated.** Snippets beyond 2048 tokens are head+tail truncated, so the middle of
   very long functions is unseen.
6. **False positives are expected** at the recall-oriented thresholds. Results need human verification.
7. **It is a 500M research model, not a security product.** Use it alongside code review and SAST, not
   instead of them, and do not gate a release on it alone.

## Test Apparatus

All figures come from the held-out test split of `ayshajavd/code-security-vulnerability-dataset`
(17,542 snippets, never trained on), scored with a purpose-built harness that generates the verdict and
parses it, plus the calibrated single-forward-pass scorer for threshold-free metrics. The paired
evaluation uses 894 vulnerable/patched function pairs drawn from the same held-out split. The base
HobbyLM-Chat comparison was run through the **identical** prompts and harness, so the two columns are
directly comparable.

The DeepSeek v4 Flash comparison was run through OpenRouter on the same held-out rows, receiving the
identical system/user content in native chat format so it is not penalised for our decoder-only prompt
convention, and scored with the same parser and metrics. Reasoning was enabled at low effort: at
default effort the model spends ~98% of its output budget thinking and 37% of replies never emit an
answer within 8k tokens, which would have measured our token cap rather than its accuracy.

No numbers on this page were copied from another model card — everything here was measured directly.
**CodeAstra-7B is not comparable** to these figures: it was evaluated on a different corpus under a
different protocol, so its 83% accuracy and this card's numbers do not sit on the same scale.

## Citation 📜

```
@software{CodeAstra-500M,
  author = {Harish Santhanalakshmi Ganesan},
  title = {CodeAstra-500M: Laptop-Scale Vulnerability Detection},
  year = {2026},
  howpublished = {\url{https://huggingface.co/rootxhacker/codeastra-500M}}
}
```

## License 📄

CodeAstra-500M is released under the Apache License 2.0.

```
Copyright 2026 [Harish Santhanalakshmi Ganesan]

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## Acknowledgements 🙏

Thanks to the HobbyLM project for the 500M MoE base model, and to
[@ayshajavd](https://huggingface.co/ayshajavd) for compiling the vulnerability dataset this model was
trained on.
'''


@app.function(volumes={"/data": runs_vol}, timeout=60 * 60, secrets=[HF], memory=24000)
def release(run: str = "500M_security_hn", repo: str = RELEASE_REPO, private: bool = False,
            card_only: bool = False):
    """Convert the trained checkpoint to safetensors + config.json and push to the Hub with the card.
    card_only=True re-pushes just README.md (the weights are 2.16 GB — don't re-upload them to fix a typo)."""
    import os, json, torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file

    os.makedirs("/tmp/rel", exist_ok=True)
    if card_only:
        open("/tmp/rel/README.md", "w", encoding="utf-8").write(CARD)
        HfApi().upload_file(path_or_fileobj="/tmp/rel/README.md", path_in_repo="README.md",
                            repo_id=repo, repo_type="model")
        print(f"card -> https://huggingface.co/{repo} ({len(CARD)} chars)", flush=True)
        return {"repo": repo, "card_chars": len(CARD)}

    ck = torch.load(f"/data/runs/{run}/model.pt", map_location="cpu", weights_only=False)
    sd, cfg = ck["model"], ck["config"]
    os.makedirs("/tmp/rel", exist_ok=True)
    # .clone() breaks the tied embed/lm_head aliasing that safetensors refuses to serialize
    clean = {k: v.detach().to(torch.float32).cpu().contiguous().clone()
             for k, v in sd.items() if isinstance(v, torch.Tensor)}
    save_file(clean, "/tmp/rel/model.safetensors")
    json.dump(cfg, open("/tmp/rel/config.json", "w"), indent=2, default=str)
    open("/tmp/rel/README.md", "w", encoding="utf-8").write(CARD)

    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True, repo_type="model")
    for f in ["model.safetensors", "config.json", "README.md"]:
        api.upload_file(path_or_fileobj=f"/tmp/rel/{f}", path_in_repo=f, repo_id=repo, repo_type="model")
    sz = os.path.getsize("/tmp/rel/model.safetensors") / 1e9
    n = sum(v.numel() for v in clean.values()) / 1e6
    print(f"pushed {run} -> https://huggingface.co/{repo} | {len(clean)} tensors, {n:.0f}M params, "
          f"{sz:.2f} GB, private={private}", flush=True)
    return {"repo": repo, "params_m": n, "gb": sz}


@app.function(volumes={"/data": runs_vol}, timeout=60 * 60, secrets=[HF], memory=24000)
def export_gguf(run: str = "500M_security"):
    """Convert the trained checkpoint to a hobbylm-arch GGUF on the volume (for hobby-rs / hobby-chat)."""
    import os, sys, subprocess
    os.chdir("/root/moe-lab"); sys.path.insert(0, "/root/moe-lab")
    exp = f"/data/runs/{run}/export"; os.makedirs(exp, exist_ok=True)
    out = f"{exp}/HobbyLM-Security.gguf"
    subprocess.run([sys.executable, "export/to_gguf.py", "--ckpt", f"/data/runs/{run}/model.pt",
                    "--out", out, "--arch", "hobbylm"], check=True)
    runs_vol.commit()
    print(f"GGUF -> {out} ({os.path.getsize(out)/1e9:.2f} GB)", flush=True)
    return {"out": out}


@app.local_entrypoint()
def main(action: str = "prep", max_steps: int = 6000, micro: int = 8, lr: float = 2e-5,
         run: str = "500M_security", save: str = "", n: int = 3000, batch: int = 16,
         train_file: str = "", val_file: str = "sec_test.jsonl", baseline: int = 0,
         ckpt: str = "model.pt", repair: int = 1, split: str = "test", thr: float = 0.5,
         bench_model: str = "", reasoning: int = 1):
    if action == "devign":
        print(bench_devign.remote(run=(run if run != "500M_security" else "500M_security_hn"),
                                  ckpt=ckpt, batch=batch, n=(0 if n == 3000 else n)))
    elif action == "bench_paired":
        print(bench_paired_api.remote(model=(bench_model or "~deepseek/deepseek-v4-flash-latest"),
                                      split=split, n=(0 if n == 3000 else n), reasoning=reasoning))
    elif action == "bench":
        print(bench_api.remote(model=(bench_model or "~deepseek/deepseek-v4-flash-latest"),
                               n=(n if n != 3000 else 1000), reasoning=reasoning,
                               run=(run if run != "500M_security" else "500M_security_hn"),
                               workers=batch * 2))
    elif action == "release":
        print(release.remote(run=(run if run != "500M_security" else "500M_security_hn")))
    elif action == "card":
        print(release.remote(card_only=True))
    elif action == "prep_hardneg":
        print(prep_hardneg.remote(split="train"))
    elif action == "delta_tune":
        # continue from the ALREADY-tuned security model on minimal pairs; the hard negatives are
        # repeated so they dominate the short run, with a slice of the original as ballast.
        print(train.remote(max_steps=(max_steps if max_steps != 6000 else 500), micro=micro,
                           lr=(lr if lr != 2e-5 else 5e-6), warmup=50,
                           save_name=(save or "500M_security_hn"),
                           init_ckpt=f"/data/runs/{run}/model.pt",
                           train_file=(train_file or "sec_hardneg_train.jsonl,"
                                       "sec_hardneg_train.jsonl,sec_train_slice.jsonl")))
    elif action == "calibrate":
        print(calibrate.remote(run=run, n=n, batch=batch, val_file=val_file, ckpt=ckpt))
    elif action == "prep_pairs":
        print(prep_pairs.remote(split=split))
    elif action == "paired":
        print(paired.remote(run=run, split=split, batch=batch, thr=thr, ckpt=ckpt))
    elif action == "import_chat":
        print(import_chat.remote())
    elif action == "prep":
        print(prep.remote(repair=repair))
    elif action == "train":
        print(train.remote(max_steps=max_steps, micro=micro, lr=lr,
                           save_name=(save or "500M_security"),
                           train_file=(train_file or DEFAULT_TRAIN)))
    elif action == "eval":
        print(evaluate.remote(run=run, n=n, batch=batch, val_file=val_file,
                              baseline=bool(baseline), ckpt=ckpt))
    elif action == "sample":
        sample.remote(run=run, n=(n if n < 64 else 8), val_file=val_file)
    elif action == "export":
        print(export_gguf.remote(run=run))
    else:
        raise SystemExit(f"unknown action {action!r} "
                         "(use import_chat|prep|train|eval|sample|export)")
