"""GenEval (Ghosh et al. 2023) for the HobbyLM-Image DiT, end-to-end on Modal.

Stage 1 (H100, sharded): generate 4 images for each of the 553 GenEval prompts with a checkpoint from
the `dreamlite-cache` volume, using the same Euler+CFG sampler as the Space -> /cache/geneval/<run>/.
Stage 2 (A10G): run the UNMODIFIED official evaluator (Mask2Former + CLIP colour classifier) and
summary script on those images.

  modal run training/modal_geneval.py                       # full benchmark, shipped settings
  modal run training/modal_geneval.py --limit 8             # smoke test (first 8 prompts)
  modal run training/modal_geneval.py --action eval         # re-score existing images
  modal run training/modal_geneval.py --mdl model_1024flux3 --cfg 4.0 --neg ""
"""
import modal

app = modal.App("hobbylm-geneval")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)

GENEVAL_SHA = "af4902f24d3ca90ebbb446dd9891a59e0f82725f"
_CLONE = ("git clone https://github.com/djghosh13/geneval.git /opt/geneval && "
          f"cd /opt/geneval && git checkout {GENEVAL_SHA}")
NEG_DEFAULT = "blurry, low quality, watermark, signature, text, jpeg artifacts, deformed, distorted"

img_gen = (modal.Image.debian_slim(python_version="3.11")
           .apt_install("git")
           .pip_install("torch", "numpy", "diffusers>=0.32.0", "transformers", "pillow", "accelerate",
                        "sentencepiece", "protobuf")
           .run_commands(_CLONE)
           .add_local_dir("hobby_image", "/root/moe-lab/hobby_image", ignore=["__pycache__", "*.pyc"]))

# Official GenEval stack: mmdet 2.x needs mmcv-full 1.x, whose prebuilt wheel is compiled against
# pip torch 1.13.x+cu117 (clip-benchmark 1.4.0 also requires torch<2) -> pin exactly that via a constraints file so no later install can swap torch
# (a mismatched torch gives "undefined symbol ... CUDACachingAllocator" when importing mmcv.ops).
# yapf is pinned because >=0.40.2 breaks mmcv 1.x configs. The last build step import-checks the stack.
_DET = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
img_eval = (modal.Image.debian_slim(python_version="3.10")
            .apt_install("git", "wget", "libgl1", "libglib2.0-0", "build-essential")
            .run_commands("printf 'torch==1.13.1+cu117\\ntorchvision==0.14.1+cu117\\nnumpy==1.23.5\\n' > /opt/constraints.txt")
            .env({"PIP_CONSTRAINT": "/opt/constraints.txt",
                  "PIP_EXTRA_INDEX_URL": "https://download.pytorch.org/whl/cu117"})
            .run_commands(
                "pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 numpy==1.23.5",
                "pip install pandas==1.5.3 yapf==0.40.1 timm==0.9.2 open-clip-torch==2.20.0 "
                "clip-benchmark==1.4.0 opencv-python-headless==4.7.0.72 pillow",
                "pip install mmcv-full==1.7.2 --only-binary mmcv-full "
                "-f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html",
                "git clone -b 2.x --depth 1 https://github.com/open-mmlab/mmdetection.git /opt/mmdetection "
                "&& cd /opt/mmdetection && pip install -e .",
                "python -c \"import torch, mmcv.ops, open_clip; from mmdet.apis import init_detector; "
                "from clip_benchmark.metrics import zeroshot_classification; print(torch.__version__, mmcv.__version__)\"",
                _CLONE,
                "mkdir -p /opt/det && wget -q https://download.openmmlab.com/mmdetection/v2.0/mask2former/"
                f"{_DET}/{_DET}_20220504_001756-743b7d99.pth -O /opt/det/{_DET}.pth"))


@app.function(image=img_gen, gpu="H100", timeout=2 * 60 * 60, volumes={"/cache": vol})
def gen_shard(run: str, mdl: str, shard: int, n_shards: int, res: int = 1024, n_steps: int = 60,
              cfg: float = 5.0, neg: str = NEG_DEFAULT, n_samples: int = 4, seed: int = 0,
              limit: int = 0, pb: int = 8):
    """Generate n_samples images for every prompt whose index % n_shards == shard. Resumable."""
    import os, sys, json, torch, numpy as np
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTextModel, CLIPTokenizer
    from PIL import Image
    from hobby_image.dit import HobbyImageDiT, DiTConfig
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    metas = [json.loads(l) for l in open("/opt/geneval/prompts/evaluation_metadata.jsonl")]
    if limit:
        metas = metas[:limit]
    outdir = f"/cache/geneval/{run}"
    todo = []
    for i, m in enumerate(metas):
        if i % n_shards != shard:
            continue
        sp = f"{outdir}/{i:05d}/samples"
        if os.path.isdir(sp) and len([f for f in os.listdir(sp) if f.endswith(".png")]) >= n_samples:
            continue
        todo.append((i, m))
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
        pb = pb * 2 if res <= 512 else pb

    @torch.no_grad()
    def encode(texts):
        ids = tok(texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return clip(ids).last_hidden_state.float()

    def save(arr, path):
        Image.fromarray(arr).save(path, compress_level=1)

    pool = ThreadPoolExecutor(8)
    done = 0
    for b in range(0, len(todo), pb):
        chunk = todo[b:b + pb]
        prompts = [m["prompt"] for _, m in chunk for _ in range(n_samples)]
        n = len(prompts)
        # per-image seed = seed + prompt_index * n_samples + sample_index (independent of batching/sharding)
        z = torch.cat([torch.randn(1, 32, lat, lat, device=dev,
                                   generator=torch.Generator(dev).manual_seed(seed + i * n_samples + k))
                       for i, _ in chunk for k in range(n_samples)])
        with torch.no_grad():
            if v2:                                                      # single panel, CLIP+T5 context
                ctx, mask = V2.encode_text(prompts, tok, clip, t5_tok, t5, fusion, dev)
                uctx, umask = (V2.encode_text([neg] * n, tok, clip, t5_tok, t5, fusion, dev) if neg
                               else V2.null_like(ctx, mask))
                z = V2.sample(model, ctx, mask, uctx, umask, z, n_steps=n_steps, cfg=cfg, shift=V2.ckpt_shift(v2, res))
            else:                                                       # v1: two-panel canvas, CLIP only
                ctx = encode(prompts)
                uncond = encode([neg] * n) if neg else torch.zeros_like(ctx)   # same convention as the Space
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
        futs = []
        for ci, (i, m) in enumerate(chunk):
            d = f"{outdir}/{i:05d}"
            os.makedirs(f"{d}/samples", exist_ok=True)
            with open(f"{d}/metadata.jsonl", "w") as fp:
                json.dump(m, fp)
            for k in range(n_samples):
                futs.append(pool.submit(save, arrs[ci * n_samples + k], f"{d}/samples/{k:04d}.png"))
        for f in futs:
            f.result()
        done += len(chunk)
        print(f"[s{shard}] {done}/{len(todo)} prompts", flush=True)
        if (b // pb) % 10 == 9:
            vol.commit()
    vol.commit()
    return {"shard": shard, "generated": done}


@app.function(image=img_eval, gpu="A10G", timeout=2 * 60 * 60, volumes={"/cache": vol})
def evaluate(run: str):
    """Official evaluate_images.py + summary_scores.py over /cache/geneval/<run>/."""
    import subprocess, os
    imagedir = f"/cache/geneval/{run}"
    n = sum(1 for d in os.listdir(imagedir) if d.isdigit())
    print(f"evaluating {n} prompt folders in {imagedir}", flush=True)
    res = f"{imagedir}/results.jsonl"
    cfgp = f"/opt/mmdetection/configs/mask2former/{_DET}.py"
    p = subprocess.run(["python", "/opt/geneval/evaluation/evaluate_images.py", imagedir, "--outfile", res,
                        "--model-config", cfgp, "--model-path", "/opt/det"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-3000:]); print(p.stderr[-6000:])
        raise RuntimeError("evaluate_images.py failed")
    s = subprocess.run(["python", "/opt/geneval/evaluation/summary_scores.py", res],
                       capture_output=True, text=True, check=True).stdout
    with open(f"{imagedir}/summary.txt", "w") as fp:
        fp.write(s)
    vol.commit()
    print(s, flush=True)
    return {"prompt_folders": n, "summary": s, "results": open(res).read()}


@app.local_entrypoint()
def main(action: str = "all", mdl: str = "model_1024flux4", res: int = 1024, steps: int = 60,
         cfg: float = 5.0, neg: str = NEG_DEFAULT, shards: int = 4, limit: int = 0, seed: int = 0,
         run: str = ""):
    import os
    run = run or f"{mdl}_s{steps}_cfg{cfg:g}_{'neg' if neg else 'zero'}" + (f"_lim{limit}" if limit else "")
    print(f"run = {run}")
    if action in ("all", "gen"):
        args = [(run, mdl, i, shards, res, steps, cfg, neg, 4, seed, limit) for i in range(shards)]
        for r in gen_shard.starmap(args):
            print(r)
    if action in ("all", "eval"):
        r = evaluate.remote(run)
        os.makedirs("eval/geneval_results", exist_ok=True)
        with open(f"eval/geneval_results/{run}.jsonl", "w") as f:
            f.write(r["results"])
        with open(f"eval/geneval_results/{run}.txt", "w") as f:
            f.write(r["summary"])
        print(r["summary"])
        print(f"wrote eval/geneval_results/{run}.jsonl + .txt ({r['prompt_folders']} prompt folders)")
