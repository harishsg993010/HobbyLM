"""Inference-only sampler sweep for HobbyLM-Image v2, scored on a GenEval 2 subset.

No training. For each variant (timestep shift, guidance flavour, solver, raw vs EMA weights) this
  1. generates one image per prompt for a fixed 240-prompt GenEval 2 subset (30 per atomicity 3..10,
     per-image seed = seed + prompt index, so variants are PAIRED and `base` reproduces the full run), and
  2. scores them with the official Soft-TIFA code (evaluation.soft_tifa from facebookresearch/GenEval2 at
     the pinned commit, Qwen3-VL-8B) - imported once so the judge loads a single time for all variants.
It also renders a fidelity contact sheet (fixed prompts x variants) per checkpoint for eyeballing, since
Soft-TIFA measures prompt alignment, not image quality.

Sampler conventions: t in [0,1], 0 = noise, 1 = data, sigma = 1 - t, v = data - noise.
  shift s   : SD3/SANA time shift of the sigma grid, sigma' = s*sigma / (1 + (s-1)*sigma)
  interval  : CFG only while lo <= sigma <= hi, conditional-only elsewhere (Kynkaanniemi et al. 2024)
  apg       : Adaptive Projected Guidance on the denoised prediction (Sadat et al. 2024); the norm
              radius is a heuristic (0.2 * sqrt(latent size)), not a tuned value
  zero      : CFG-Zero* (optimised uncond scale + zeroed first steps)
  autog     : autoguidance - guide with a weaker checkpoint's CONDITIONAL prediction (Karras et al. 2024)

  modal run training/modal_sampler_sweep.py                    # full sweep (both checkpoints)
  modal run training/modal_sampler_sweep.py --only 512         # one group
  modal run training/modal_sampler_sweep.py --action eval      # re-score existing images
"""
import modal

app = modal.App("hobbylm-sampler-sweep")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
HF = modal.Secret.from_name("huggingface")

GENEVAL2_SHA = "a6e82d2289e8d418f27f0adee77908b07060eea3"
_CLONE = ("git clone https://github.com/facebookresearch/GenEval2.git /opt/geneval2 && "
          f"cd /opt/geneval2 && git checkout {GENEVAL2_SHA}")
DATA = "/opt/geneval2/geneval2_data.jsonl"

img_gen = (modal.Image.debian_slim(python_version="3.11")
           .apt_install("git")
           .pip_install("torch", "numpy", "diffusers>=0.32.0", "transformers", "pillow", "accelerate",
                        "sentencepiece", "protobuf")
           .run_commands(_CLONE)
           .add_local_dir("hobby_image", "/root/moe-lab/hobby_image", ignore=["__pycache__", "*.pyc"]))
img_eval = (modal.Image.debian_slim(python_version="3.11")
            .apt_install("git")
            .pip_install("torch", "torchvision", "transformers==4.57.0", "pillow", "tqdm", "scipy", "accelerate")
            .run_commands(_CLONE)
            .env({"HF_HOME": "/hf"}))

# name -> sampler options. w = guidance scale. Unlisted keys take the defaults in _sample().
V512 = {
    "base":            dict(),
    "shift2":          dict(shift=2.0),
    "shift3":          dict(shift=3.0),
    "shift3_cfg3":     dict(shift=3.0, w=3.0),
    "shift3_cfg6":     dict(shift=3.0, w=6.0),
    "shift3_interval": dict(shift=3.0, guid="interval", lo=0.15, hi=0.9),
    "shift3_apg":      dict(shift=3.0, guid="apg"),
    "shift3_zero":     dict(shift=3.0, guid="zero"),
    "shift3_heun25":   dict(shift=3.0, solver="heun", steps=25),
    "shift3_autog2":   dict(shift=3.0, guid="autog", w=2.0, guide="model_v2_smoke"),
    "raw_shift3":      dict(shift=3.0, raw=True),
}
V1024 = {
    "base":       dict(),
    "shift4":     dict(shift=4.0),
    "raw_base":   dict(raw=True),
    "raw_shift4": dict(shift=4.0, raw=True),
    "shift4_apg": dict(shift=4.0, guid="apg"),
}
GROUPS = {"512": ("model_v2_512", 512, V512), "1024": ("model_v2_1024", 1024, V1024)}
SHEET_PROMPTS = [
    "a golden retriever puppy playing in a field of wildflowers",
    "a red sports car on a coastal highway",
    "a bowl of fresh strawberries on a kitchen counter",
    "a small electric car charging at a station in a futuristic city",
    "a professional headshot portrait of a woman, studio lighting, sharp focus",
    "a blue bicycle leaning against a brick wall",
]


def _subset(per_atom: int = 30):
    """Fixed GenEval 2 subset: `per_atom` prompts at each atomicity, chosen with a fixed RNG."""
    import json, random
    data = [json.loads(l) for l in open(DATA)]
    rng = random.Random(0)
    idx = []
    for a in range(3, 11):
        idx += rng.sample([i for i, d in enumerate(data) if d["atom_count"] == a], per_atom)
    return sorted(idx), data


@app.function(image=img_gen, gpu="H100", timeout=2 * 60 * 60, volumes={"/cache": vol}, secrets=[HF])
def gen(tag: str, group: str, seed: int = 0, per_atom: int = 30):
    import os, sys, io, torch
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, AutoTokenizer
    from PIL import Image, ImageDraw
    from hobby_image.dit import HobbyImageDiT, DiTConfig
    from hobby_image import v2 as V2
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    mdl, res, variants = GROUPS[group]
    idx, data = _subset(per_atom)
    lat = res // 32
    pb = 64 if res <= 512 else 16

    ae = AutoencoderDC.from_pretrained("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", torch_dtype=torch.bfloat16).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(V2.CLIP_ID)
    clip = CLIPTextModel.from_pretrained(V2.CLIP_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    t5_tok = AutoTokenizer.from_pretrained(V2.T5_ID)
    t5 = T5EncoderModel.from_pretrained(V2.T5_ID, torch_dtype=torch.bfloat16).to(dev).eval()

    cache = {}

    def load(name: str, raw: bool = False):
        """(dit, fusion, lat_std, sf) from the EMA inference checkpoint, or the raw weights in *_state.pt."""
        if (name, raw) not in cache:
            ck = torch.load(f"/cache/{name}{'_state' if raw else ''}.pt", map_location="cpu", weights_only=False)
            dit = HobbyImageDiT(DiTConfig(**ck["cfg_dict"])).to(dev).eval()
            fusion = V2.TextFusion(1024, dit.cfg.ctx_dim).to(dev).eval()
            dit.load_state_dict(ck["raw_dit" if raw else "sd"]); fusion.load_state_dict(ck["raw_fusion" if raw else "fusion"])
            cache[(name, raw)] = (dit, fusion, float(ck["lat_std"]), float(ck["sf"]))
            del ck
        return cache[(name, raw)]

    @torch.no_grad()
    def _sample(prompts, z, o):
        dit, fusion, lat_std, sf = load(mdl, o.get("raw", False))
        n = z.shape[0]
        steps, shift, w, guid, solver = o.get("steps", 50), o.get("shift", 1.0), o.get("w", 4.5), o.get("guid", "cfg"), o.get("solver", "euler")
        ctx, mask = V2.encode_text(prompts, tok, clip, t5_tok, t5, fusion, dev)
        uctx, umask = V2.null_like(ctx, mask)
        if guid == "autog":
            gdit, gfusion, _, _ = load(o["guide"])
            gctx, gmask = V2.encode_text(prompts, tok, clip, t5_tok, t5, gfusion, dev)
        task = torch.zeros(n, dtype=torch.long, device=dev)
        pad = torch.zeros(n, 2, z.shape[2], z.shape[3], device=dev)
        sig = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        sig = shift * sig / (1 + (shift - 1) * sig)
        ts = 1 - sig
        mom = torch.zeros_like(z)                               # APG running average of the update
        radius = 0.2 * (z[0].numel() ** 0.5)

        def net(m, zz, t, c, mk):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return m(torch.cat([zz, pad], dim=1), torch.full((n,), float(t), device=dev), c, task, mk).float()

        def velocity(zz, t, i):
            nonlocal mom
            s = 1 - float(t)
            vc = net(dit, zz, t, ctx, mask)
            if guid == "autog":
                vg = net(gdit, zz, t, gctx, gmask)
                return vg + w * (vc - vg)
            if guid == "interval" and not (o["lo"] <= s <= o["hi"]):
                return vc
            vu = net(dit, zz, t, uctx, umask)
            if guid == "zero":
                if i < 2:                                       # zero-init: skip the first 4% of steps
                    return torch.zeros_like(vc)
                a = (vc * vu).flatten(1).sum(1) / (vu * vu).flatten(1).sum(1).clamp_min(1e-8)
                vu = vu * a[:, None, None, None]
                return vu + w * (vc - vu)
            if guid == "apg":
                xc, xu = zz + s * vc, zz + s * vu               # denoised predictions
                diff = xc - xu
                mom = diff - 0.5 * mom; diff = mom              # negative momentum (beta = -0.5)
                nrm = diff.flatten(1).norm(dim=1).clamp_min(1e-8)
                diff = diff * (radius / nrm).clamp(max=1.0)[:, None, None, None]
                unit = xc / xc.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None, None]
                par = (diff * unit).flatten(1).sum(1)[:, None, None, None] * unit
                xg = xc + (w - 1) * (diff - par)                # eta = 0: drop the parallel component
                return (xg - zz) / max(s, 1e-4)
            return vu + w * (vc - vu)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            v0 = velocity(z, t0, i)
            if solver == "heun" and i < steps - 1:
                zp = z + v0 * (t1 - t0)
                v1 = velocity(zp, t1, i)
                z = z + 0.5 * (v0 + v1) * (t1 - t0)
            else:
                z = z + v0 * (t1 - t0)
        out = []
        for j in range(0, n, 8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(ae.decode((z[j:j + 8] * lat_std / sf).bfloat16()).sample.float().clamp(-1, 1))
        return ((torch.cat(out).permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()

    def noise(seeds):
        return torch.cat([torch.randn(1, 32, lat, lat, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in seeds])

    pool = ThreadPoolExecutor(8)
    sheet_rows = {}
    for name, o in variants.items():
        outdir = f"/cache/g2sweep/{tag}/{group}_{name}"
        os.makedirs(outdir, exist_ok=True)
        todo = [i for i in idx if not os.path.exists(f"{outdir}/{i:05d}.png")]
        for b in range(0, len(todo), pb):
            ch = todo[b:b + pb]
            arr = _sample([data[i]["prompt"] for i in ch], noise([seed + i for i in ch]), o)
            list(pool.map(lambda a: Image.fromarray(a[0]).save(f"{outdir}/{a[1]:05d}.png", compress_level=1), zip(arr, ch)))
        sheet_rows[name] = _sample(SHEET_PROMPTS, noise([seed + 10_000 + k for k in range(len(SHEET_PROMPTS))]), o)
        print(f"[{group}] {name}: {len(todo)} generated ({len(idx)} in subset)", flush=True)
        vol.commit()

    T, hdr = (512 if res <= 512 else 768), 34                    # contact sheet: rows = prompts, columns = variants
    names = list(variants)
    sh = Image.new("RGB", (T * len(names), hdr + T * len(SHEET_PROMPTS)), (18, 18, 18)); d = ImageDraw.Draw(sh)
    for c, name in enumerate(names):
        d.text((c * T + 8, 10), f"{mdl} | {name}", fill=(235, 235, 235))
        for r in range(len(SHEET_PROMPTS)):
            sh.paste(Image.fromarray(sheet_rows[name][r]).resize((T, T), Image.LANCZOS), (c * T, hdr + r * T))
    buf = io.BytesIO(); sh.save(buf, format="JPEG", quality=90)
    return {"group": group, "variants": names, "idx": idx, "sheet": buf.getvalue()}


@app.function(image=img_eval, gpu="L40S", timeout=4 * 60 * 60, volumes={"/cache": vol, "/hf": hf_vol}, secrets=[HF])
def evaluate(tag: str, groups: str, per_atom: int = 30):
    """Soft-TIFA per-atom scores for every variant, with the official soft_tifa() and one judge load."""
    import os, sys, json
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3-VL-8B-Instruct")
    os.chdir("/opt/geneval2"); sys.path.insert(0, "/opt/geneval2")
    import evaluation                                            # loads Qwen3-VL-8B at import (official module, unmodified)
    idx, data = _subset(per_atom)
    out = {}
    for group in groups.split(","):
        for name in GROUPS[group][2]:
            d = f"/cache/g2sweep/{tag}/{group}_{name}"
            sp = f"{d}/scores.json"
            if os.path.exists(sp):
                out[f"{group}_{name}"] = json.load(open(sp)); continue
            if any(not os.path.exists(f"{d}/{i:05d}.png") for i in idx):
                print(f"{group}_{name}: images missing, skipped", flush=True); continue
            sc = [evaluation.soft_tifa(data[i]["vqa_list"], f"{d}/{i:05d}.png")[1] for i in idx]
            json.dump(sc, open(sp, "w")); vol.commit()
            out[f"{group}_{name}"] = sc
            gm = 100 * sum(float(evaluation.gmean(s)) for s in sc) / len(sc)
            am = 100 * sum(sum(s) / len(s) for s in sc) / len(sc)
            print(f"{group}_{name}: GM {gm:.2f}  AM {am:.2f}", flush=True)
    return {"idx": idx, "skills": [data[i]["skills"] for i in idx], "atoms": [data[i]["atom_count"] for i in idx], "scores": out}


@app.local_entrypoint()
def main(action: str = "all", tag: str = "s1", only: str = "", seed: int = 0):
    import os, json
    groups = [g for g in GROUPS if not only or g in only.split(",")]
    os.makedirs("eval/geneval2_results", exist_ok=True)
    if action in ("all", "gen"):
        for r in gen.starmap([(tag, g, seed) for g in groups]):
            p = f"eval/geneval2_results/sweep_{tag}_{r['group']}_sheet.jpg"
            open(p, "wb").write(r["sheet"]); print("wrote", p, r["variants"])
    if action in ("all", "eval"):
        r = evaluate.remote(tag, ",".join(groups))
        p = f"eval/geneval2_results/sweep_{tag}_scores.json"
        json.dump(r, open(p, "w")); print("wrote", p, list(r["scores"]))
