"""GenEval 2 (Kamath et al. 2025, arXiv:2512.16853) for the HobbyLM-Image DiT, end-to-end on Modal.

Stage 1 (H100, sharded): generate ONE image for each of the 800 GenEval 2 prompts with a checkpoint
from the `dreamlite-cache` volume (same Euler+CFG sampler as modal_geneval.py) -> /cache/geneval2/<run>/.
Stage 2 (L40S): run the UNMODIFIED official evaluation.py (Soft-TIFA with Qwen3-VL-8B-Instruct) and
soft_tifa_analysis.py from facebookresearch/GenEval2 at a pinned commit.

Reported numbers: Soft-TIFA GM (prompt-level, printed by evaluation.py), Soft-TIFA AM (atom-level, the
arithmetic mean of the same per-atom scores, computed here exactly as evaluation.py does for
--method soft_tifa_am, so the VQA model runs once), and the official per-skill / per-atomicity analysis.
The benchmark data and code are CC BY-NC 4.0; they are cloned into the image, not vendored here.

  modal run training/modal_geneval2.py --mdl model_v2_512 --res 512 --limit 8     # smoke test
  modal run training/modal_geneval2.py --mdl model_v2_1024 --res 1024             # full benchmark
  modal run training/modal_geneval2.py --mdl model_v2_1024 --res 1024 --action eval   # re-score existing images
  modal run training/modal_geneval2.py --mdl model_1024flux4 --steps 60 --cfg 5.0 --neg default   # v1 baseline
"""
import modal

app = modal.App("hobbylm-geneval2")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
HF = modal.Secret.from_name("huggingface")

GENEVAL2_SHA = "a6e82d2289e8d418f27f0adee77908b07060eea3"
_CLONE = ("git clone https://github.com/facebookresearch/GenEval2.git /opt/geneval2 && "
          f"cd /opt/geneval2 && git checkout {GENEVAL2_SHA}")
DATA = "/opt/geneval2/geneval2_data.jsonl"
VQA_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
NEG_DEFAULT = "blurry, low quality, watermark, signature, text, jpeg artifacts, deformed, distorted"

img_gen = (modal.Image.debian_slim(python_version="3.11")
           .apt_install("git")
           .pip_install("torch", "numpy", "diffusers>=0.32.0", "transformers", "pillow", "accelerate",
                        "sentencepiece", "protobuf")
           .run_commands(_CLONE)
           .add_local_dir("hobby_image", "/root/moe-lab/hobby_image", ignore=["__pycache__", "*.pyc"]))

# README install line (torch transformers==4.57.0 pillow tqdm scipy) plus what evaluation.py needs at
# run time but the README omits: accelerate (device_map="auto") and torchvision (Qwen image processor).
img_eval = (modal.Image.debian_slim(python_version="3.11")
            .apt_install("git")
            .pip_install("torch", "torchvision", "transformers==4.57.0", "pillow", "tqdm", "scipy", "accelerate")
            .run_commands(_CLONE)
            .env({"HF_HOME": "/hf"}))


@app.function(image=img_gen, gpu="H100", timeout=2 * 60 * 60, volumes={"/cache": vol}, secrets=[HF])
def gen_shard(run: str, mdl: str, shard: int, n_shards: int, res: int = 1024, n_steps: int = 50,
              cfg: float = 4.5, neg: str = "", seed: int = 0, limit: int = 0, pb: int = 32):
    """Generate one image for every prompt whose index % n_shards == shard. Resumable.
    Per-image seed = seed + prompt_index (independent of batching / sharding)."""
    import os, sys, json, torch
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTextModel, CLIPTokenizer
    from PIL import Image
    from hobby_image.dit import HobbyImageDiT, DiTConfig
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    metas = [json.loads(l) for l in open(DATA)]
    if limit:
        metas = metas[:limit]
    outdir = f"/cache/geneval2/{run}"
    os.makedirs(outdir, exist_ok=True)
    todo = [(i, m["prompt"]) for i, m in enumerate(metas)
            if i % n_shards == shard and not os.path.exists(f"{outdir}/{i:05d}.png")]
    print(f"[s{shard}] {len(todo)} prompts to generate -> {outdir}", flush=True)
    if not todo:
        return {"shard": shard, "generated": 0}

    ckpt = torch.load(f"/cache/{mdl}.pt", map_location=dev)
    lat_std, sf, lat = ckpt["lat_std"], ckpt["sf"], res // 32
    model = HobbyImageDiT(DiTConfig(**ckpt["cfg_dict"])).to(dev).eval()
    model.load_state_dict(ckpt["sd"])
    ae = AutoencoderDC.from_pretrained("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers",
                                       torch_dtype=torch.bfloat16).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    clip = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14",
                                         torch_dtype=torch.bfloat16).to(dev).eval()
    v2 = ckpt.get("v2")                                        # single-panel CLIP+T5 checkpoint (modal_image_v2.py)
    if v2:
        from transformers import T5EncoderModel, AutoTokenizer
        from hobby_image import v2 as V2
        fusion = V2.TextFusion(1024, model.cfg.ctx_dim).to(dev).eval()
        fusion.load_state_dict(ckpt["fusion"])
        t5_tok = AutoTokenizer.from_pretrained(v2["t5"])
        t5 = T5EncoderModel.from_pretrained(v2["t5"], torch_dtype=torch.bfloat16).to(dev).eval()
    else:
        pb = pb // 2                                           # v1 runs a two-panel canvas
    if res <= 512:
        pb *= 2

    @torch.no_grad()
    def encode(texts):
        ids = tok(texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return clip(ids).last_hidden_state.float()

    pool = ThreadPoolExecutor(8)
    done = 0
    for b in range(0, len(todo), pb):
        chunk = todo[b:b + pb]
        prompts = [p for _, p in chunk]
        n = len(prompts)
        z = torch.cat([torch.randn(1, 32, lat, lat, device=dev, generator=torch.Generator(dev).manual_seed(seed + i))
                       for i, _ in chunk])
        with torch.no_grad():
            if v2:                                                      # single panel, CLIP+T5 context
                ctx, mask = V2.encode_text(prompts, tok, clip, t5_tok, t5, fusion, dev)
                uctx, umask = (V2.encode_text([neg] * n, tok, clip, t5_tok, t5, fusion, dev) if neg
                               else V2.null_like(ctx, mask))
                z = V2.sample(model, ctx, mask, uctx, umask, z, n_steps=n_steps, cfg=cfg, shift=V2.ckpt_shift(v2, res))
            else:                                                       # v1: two-panel canvas, CLIP only
                ctx = encode(prompts)
                uncond = encode([neg] * n) if neg else torch.zeros_like(ctx)
                task = torch.zeros(n, dtype=torch.long, device=dev)
                zs = torch.zeros(n, 32, lat, lat, device=dev)
                em = torch.zeros(n, 1, lat, 2 * lat, device=dev)
                for s_ in range(n_steps):                               # Euler flow-matching + CFG
                    tt = torch.full((n,), s_ / n_steps, device=dev)
                    inp = torch.cat([torch.cat([z, zs], dim=-1), em, em], dim=1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vc = model(inp, tt, ctx, task)[..., :lat].float()
                        vu = model(inp, tt, uncond, task)[..., :lat].float()
                    z = z + (vu + cfg * (vc - vu)) / n_steps
            imgs = []
            for j in range(0, n, 8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    imgs.append(ae.decode((z[j:j + 8] * lat_std / sf).bfloat16()).sample.float().clamp(-1, 1))
            imgs = torch.cat(imgs)
        arrs = ((imgs.permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        futs = [pool.submit(lambda a, p: Image.fromarray(a).save(p, compress_level=1), arrs[ci], f"{outdir}/{i:05d}.png")
                for ci, (i, _) in enumerate(chunk)]
        for f in futs:
            f.result()
        done += n
        print(f"[s{shard}] {done}/{len(todo)} prompts", flush=True)
    vol.commit()
    return {"shard": shard, "generated": done}


@app.function(image=img_eval, gpu="L40S", timeout=3 * 60 * 60, volumes={"/cache": vol, "/hf": hf_vol}, secrets=[HF])
def evaluate(run: str, limit: int = 0):
    """Official evaluation.py (--method soft_tifa_gm) + soft_tifa_analysis.py over /cache/geneval2/<run>/."""
    import subprocess, os, json, sys
    from huggingface_hub import snapshot_download
    snapshot_download(VQA_MODEL)                               # cached on the hf-cache volume after the first run
    hf_vol.commit()
    imagedir = f"/cache/geneval2/{run}"
    lines = open(DATA).read().splitlines()
    bench = DATA
    if limit:                                                  # smoke test: the script requires an image for every prompt
        bench = "/tmp/geneval2_subset.jsonl"
        open(bench, "w").write("\n".join(lines[:limit]) + "\n")
        lines = lines[:limit]
    paths = {json.loads(l)["prompt"]: f"{imagedir}/{i:05d}.png" for i, l in enumerate(lines)}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(paths)} images missing in {imagedir} (e.g. {missing[0]}); run --action gen")
    json.dump(paths, open("/tmp/image_paths.json", "w"))
    scores_p = f"{imagedir}/score_lists.json"
    print(f"evaluating {len(paths)} images in {imagedir}", flush=True)
    p = subprocess.run([sys.executable, "evaluation.py", "--benchmark_data", bench, "--image_filepath_data",
                        "/tmp/image_paths.json", "--method", "soft_tifa_gm", "--output_file", scores_p],
                       cwd="/opt/geneval2", stdout=subprocess.PIPE, text=True)      # stderr (tqdm) streams to the log
    print(p.stdout, flush=True)
    if p.returncode != 0:
        raise RuntimeError("evaluation.py failed")
    score_lists = json.load(open(scores_p))
    gm_line = [l for l in p.stdout.splitlines() if l.startswith("Score:")][-1]
    am = 100 * sum(sum(s) / len(s) for s in score_lists) / len(score_lists)
    summary = (f"GenEval 2 | run {run} | {len(score_lists)} prompts | Soft-TIFA, {VQA_MODEL}, GenEval2@{GENEVAL2_SHA[:7]}\n"
               f"Soft-TIFA GM (prompt-level): {float(gm_line.split()[1]):.2f}\n"
               f"Soft-TIFA AM (atom-level):   {am:.2f}\n")
    a = subprocess.run([sys.executable, "soft_tifa_analysis.py", "--benchmark_data", bench, "--score_data", scores_p],
                       cwd="/opt/geneval2", capture_output=True, text=True)
    # the analysis script divides by per-bucket totals, so it fails on a subset that lacks a skill / atomicity
    summary += "\n" + (a.stdout if a.returncode == 0 else f"[soft_tifa_analysis.py failed: {a.stderr.strip().splitlines()[-1]}]\n")
    with open(f"{imagedir}/summary.txt", "w") as fp:
        fp.write(summary)
    vol.commit()
    print(summary, flush=True)
    return {"n": len(score_lists), "summary": summary, "scores": json.dumps(score_lists)}


@app.local_entrypoint()
def main(action: str = "all", mdl: str = "model_v2_1024", res: int = 1024, steps: int = 50, cfg: float = 4.5,
         neg: str = "", shards: int = 4, limit: int = 0, seed: int = 0, run: str = ""):
    import os
    neg = NEG_DEFAULT if neg == "default" else neg
    run = run or f"{mdl}_{res}_s{steps}_cfg{cfg:g}_{'neg' if neg else 'zero'}" + (f"_lim{limit}" if limit else "")
    print(f"run = {run}")
    if action in ("all", "gen"):
        n = 1 if limit and limit <= 64 else shards
        for r in gen_shard.starmap([(run, mdl, i, n, res, steps, cfg, neg, seed, limit) for i in range(n)]):
            print(r)
    if action in ("all", "eval"):
        r = evaluate.remote(run, limit)
        os.makedirs("eval/geneval2_results", exist_ok=True)
        with open(f"eval/geneval2_results/{run}_scores.json", "w") as f:
            f.write(r["scores"])
        with open(f"eval/geneval2_results/{run}.txt", "w") as f:
            f.write(r["summary"])
        print(r["summary"])
        print(f"wrote eval/geneval2_results/{run}.txt + _scores.json ({r['n']} prompts)")
