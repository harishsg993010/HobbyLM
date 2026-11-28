"""HobbyLM-Image v2: human-generation diagnostics and inference-time fixes (no training).

  modal run training/modal_human_fix.py --action diag     # AE round-trip by face size, close-up hands, training-cache audit
  modal run training/modal_human_fix.py --action detail   # face detailer (detect head -> regenerate as close-up -> paste back)
  modal run training/modal_human_fix.py --action bestof   # best-of-N by person count for multi-person prompts

Head / person detection uses torchvision Keypoint R-CNN (body keypoints), so a head is found even when
the generated face is a blank mask. Outputs land in eval/human_fix/.
"""
import modal

app = modal.App("hobbylm-human-fix")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "torchvision", "numpy", "diffusers>=0.32.0", "transformers", "pillow", "accelerate",
                    "sentencepiece", "protobuf", "datasets")
       .add_local_dir("hobby_image", "/root/moe-lab/hobby_image", ignore=["__pycache__", "*.pyc"]))

HUMANS = [
    "a portrait of an elderly man with a white beard, soft window light",
    "a young woman with curly hair smiling in a sunlit park",
    "a chef in a white uniform cooking in a restaurant kitchen",
    "a little girl in a yellow raincoat jumping in a puddle",
    "a man in a suit walking down a busy city street",
    "a woman reading a book in a cozy cafe",
    "a surfer riding a large wave at sunset",
    "two friends laughing together at a beach bonfire",
    "a farmer standing in a wheat field holding a basket of vegetables",
    "a basketball player dunking the ball in an indoor arena",
]
HANDS = [
    "a close-up photo of an open human hand, palm facing the camera",
    "a close-up of a hand holding a red apple",
    "a close-up of two hands shaking, business handshake",
    "a close-up of a hand writing with a pen on paper",
    "a close-up of a hand giving a thumbs up",
]
MULTI = [
    ("two friends laughing together at a beach bonfire", 2),
    ("a couple walking hand in hand on a beach", 2),
    ("a man and a woman sitting at a dinner table", 2),
    ("three children playing soccer in a park", 3),
]
# Reference set for before/after comparisons of finetunes (fixed seeds): mid-distance and group prompts
# with the expected number of people, plus objects and scenes to catch regressions outside people.
GROUP = [
    ("a full-body photo of a woman in a red dress standing on a city sidewalk", 1),
    ("a man in a denim jacket leaning against a brick wall, half-body shot", 1),
    ("a young man jogging through a park in the morning, full body", 1),
    ("an elderly woman watering flowers in a garden", 1),
    ("a teenage boy riding a skateboard down a street", 1),
    ("a woman holding a cup of coffee at a kitchen table", 1),
    ("a man holding an umbrella in the rain", 1),
    ("a girl holding a small puppy in her arms", 1),
    ("a construction worker in a yellow helmet holding a clipboard", 1),
    ("a ballet dancer leaping on a stage", 1),
    ("two women talking at an outdoor cafe table", 2),
    ("a father and his son fishing on a wooden dock", 2),
    ("two businessmen shaking hands in an office", 2),
    ("a bride and groom standing in front of a church", 2),
    ("two children building a sandcastle on a beach", 2),
    ("three friends taking a selfie on a mountain trail", 3),
    ("three musicians playing guitars on a small stage", 3),
    ("a family of three having a picnic in a park", 3),
    ("three coworkers standing around a laptop in an office", 3),
    ("a group of four people walking across a crosswalk", 4),
]
OBJECTS = [
    "a red sports car parked on a coastal road", "a vintage blue pickup truck in front of a barn",
    "a yellow taxi driving through a rainy city street at night", "a white SUV on a mountain road",
    "a black motorcycle parked beside a cafe", "a photo of a bench", "a photo of two dogs",
    "a photo of a red apple and a green cup", "a photo of a cat to the left of a chair", "a photo of three clocks",
    "a yellow school bus on a city street", "a blue bicycle leaning against a brick wall",
    "a snow-capped mountain reflected in a calm lake", "a bowl of ramen with a soft-boiled egg on a wooden table",
    "a cozy living room with a fireplace and a bookshelf",
]
AUDIT = ["flux6m", "t2i2m", "coco", "blip3o", "mj", "echo_if", "echo_sf", "sgpt"]


class Rig:
    def __init__(self, mdl):
        import sys, torch
        sys.path.insert(0, "/root/moe-lab")
        from diffusers import AutoencoderDC
        from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, AutoTokenizer
        from torchvision.models.detection import keypointrcnn_resnet50_fpn
        from hobby_image.dit import HobbyImageDiT, DiTConfig
        from hobby_image import v2 as V2
        self.torch, self.V2, self.dev = torch, V2, "cuda"
        ck = torch.load(f"/cache/{mdl}.pt", map_location="cuda")
        self.lat_std, self.sf, self.meta = float(ck["lat_std"]), float(ck["sf"]), ck["v2"]
        self.model = HobbyImageDiT(DiTConfig(**ck["cfg_dict"])).cuda().eval(); self.model.load_state_dict(ck["sd"])
        self.fusion = V2.TextFusion(1024, self.model.cfg.ctx_dim).cuda().eval(); self.fusion.load_state_dict(ck["fusion"])
        self.ae = AutoencoderDC.from_pretrained("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", torch_dtype=torch.bfloat16).cuda().eval()
        self.tok = CLIPTokenizer.from_pretrained(V2.CLIP_ID)
        self.clip = CLIPTextModel.from_pretrained(V2.CLIP_ID, torch_dtype=torch.bfloat16).cuda().eval()
        self.t5_tok = AutoTokenizer.from_pretrained(ck["v2"]["t5"])
        self.t5 = T5EncoderModel.from_pretrained(ck["v2"]["t5"], torch_dtype=torch.bfloat16).cuda().eval()
        self.det = keypointrcnn_resnet50_fpn(weights="DEFAULT").cuda().eval()

    def decode(self, z):                                    # model latents -> uint8 HWC numpy
        torch = self.torch
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(0, len(z), 8):
                out.append(self.ae.decode((z[j:j + 8] * self.lat_std / self.sf).bfloat16()).sample.float().clamp(-1, 1))
        return ((torch.cat(out).permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()

    def encode(self, pil_list):                             # PIL (multiple of 32) -> model latents
        import numpy as np
        torch = self.torch
        x = torch.from_numpy(np.stack([np.asarray(p.convert("RGB")) for p in pil_list])).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lat = self.ae.encode(x.bfloat16()).latent.float()
        return lat * self.sf / self.lat_std

    def gen(self, prompts, seed=0, res=512, steps=50, cfg=4.5, init=None, strength=1.0):
        """Euler CFG sampler; with init (model latents) starts SDEdit-style at t0 = 1 - strength."""
        torch, V2 = self.torch, self.V2
        n, lat = len(prompts), res // 32
        with torch.no_grad():
            ctx, mask = V2.encode_text(list(prompts), self.tok, self.clip, self.t5_tok, self.t5, self.fusion, "cuda")
            uctx, umask = V2.null_like(ctx, mask)
            z = torch.randn(n, 32, lat, lat, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
            i0 = 0
            if init is not None:
                i0 = int(round((1 - strength) * steps))
            sh = V2.ckpt_shift(self.meta, res)
            ts = [1 - sh * (1 - k / steps) / (1 + (sh - 1) * (1 - k / steps)) for k in range(steps + 1)]
            if init is not None:
                z = ts[i0] * init + (1 - ts[i0]) * z
            task = torch.zeros(n, dtype=torch.long, device="cuda")
            pad = torch.zeros(n, 2, lat, lat, device="cuda")
            for i in range(i0, steps):
                tt = torch.full((n,), ts[i], device="cuda")
                inp = torch.cat([z, pad], dim=1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vc = self.model(inp, tt, ctx, task, mask).float()
                    vu = self.model(inp, tt, uctx, task, umask).float()
                z = z + (vu + cfg * (vc - vu)) * (ts[i + 1] - ts[i])
        return z

    def edit(self, src, prompts, seed=0, steps=50, cfg_t=5.0, cfg_i=1.5, task=1):
        """Instruction edit: two-panel [noisy target | clean source], task 1, with separate text and image
        guidance (InstructPix2Pix style). src: model latents of the source images."""
        torch, V2 = self.torch, self.V2
        n, h, w = src.shape[0], src.shape[2], src.shape[3]
        with torch.no_grad():
            ctx, mask = V2.encode_text(list(prompts), self.tok, self.clip, self.t5_tok, self.t5, self.fusion, "cuda")
            uctx, umask = V2.null_like(ctx, mask)
            z = torch.randn(n, 32, h, w, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
            task = torch.full((n,), task, dtype=torch.long, device="cuda")   # 1 = instruction edit, 2 = glyph (text rendering)
            pad = torch.zeros(n, 2, h, 2 * w, device="cuda")
            for i in range(steps):
                tt = torch.full((n,), i / steps, device="cuda")
                a = torch.cat([torch.cat([z, src], dim=-1), pad], dim=1)
                b = torch.cat([torch.cat([z, torch.zeros_like(src)], dim=-1), pad], dim=1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vf = self.model(a, tt, ctx, task, mask).float()[..., :w]
                    vi = self.model(a, tt, uctx, task, umask).float()[..., :w]
                    vu = self.model(b, tt, uctx, task, umask).float()[..., :w]
                z = z + (vu + cfg_i * (vi - vu) + cfg_t * (vf - vi)) / steps
        return z

    def people(self, arr, thr=0.8):
        """uint8 HWC images -> per image list of dicts {box, head:(cx, cy, size), score}."""
        torch = self.torch
        res = []
        with torch.no_grad():
            for j in range(0, len(arr), 16):
                xs = [torch.from_numpy(a).cuda().permute(2, 0, 1).float() / 255 for a in arr[j:j + 16]]
                for o in self.det(xs):
                    ppl = []
                    for b, s, k in zip(o["boxes"].cpu(), o["scores"].cpu(), o["keypoints"].cpu()):
                        if s < thr:
                            continue
                        x0, y0, x1, y1 = b.tolist()
                        hp = k[:5, :2]; c = hp.mean(0)
                        d = lambda a, b_: float((k[a, :2] - k[b_, :2]).norm())
                        size = max(1.6 * d(3, 4), 3.2 * d(1, 2), 0.55 * d(5, 6), 0.13 * (y1 - y0))
                        ppl.append({"box": (x0, y0, x1, y1), "head": (float(c[0]), float(c[1]), size), "score": float(s)})
                    res.append(ppl)
        return res


def _sheet(rows, labels, cell=256, cap=22):
    """rows: list of lists of PIL images; labels: same shape of strings."""
    import io
    from PIL import Image, ImageDraw
    cols = max(len(r) for r in rows)
    g = Image.new("RGB", (cell * cols, (cell + cap) * len(rows)), (18, 18, 18)); d = ImageDraw.Draw(g)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            g.paste(im.convert("RGB").resize((cell, cell), Image.LANCZOS), (c * cell, r * (cell + cap)))
            d.text((c * cell + 4, r * (cell + cap) + cell + 5), labels[r][c][:44], fill=(235, 235, 235))
    buf = io.BytesIO(); g.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def diag(mdl: str, audit_n: int = 500):
    import glob, json, random, numpy as np, torch
    from PIL import Image, ImageFilter
    R = Rig(mdl); out = {}; rep = {}

    # 1. autoencoder round trip by face size: paste a good generated close-up at shrinking sizes, encode -> decode
    ports = [Image.fromarray(a) for a in R.decode(R.gen([HUMANS[0], HUMANS[1], HUMANS[5]], seed=0))]
    sizes = [512, 256, 160, 112, 80, 56]
    rows, labels, psnr = [], [], {s: [] for s in sizes}
    for p in ports:
        bg = p.resize((512, 512)).filter(ImageFilter.GaussianBlur(24))
        ins, rts = [], []
        for s in sizes:
            canvas = bg.copy(); o = (512 - s) // 2
            canvas.paste(p.resize((s, s), Image.LANCZOS), (o, o))
            rt = Image.fromarray(R.decode(R.encode([canvas]))[0])
            a, b = canvas.crop((o, o, o + s, o + s)), rt.crop((o, o, o + s, o + s))
            mse = ((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) ** 2).mean()
            psnr[s].append(float(10 * np.log10(255 ** 2 / max(mse, 1e-6))))
            ins.append(a); rts.append(b)
        rows += [ins, rts]
        labels += [[f"input, portrait {s}px (face ~{int(s * 0.5)}px)" for s in sizes], [f"DC-AE round trip, {s}px" for s in sizes]]
    out["ae_roundtrip.jpg"] = _sheet(rows, labels)
    rep["ae_roundtrip_psnr_by_portrait_px"] = {s: round(float(np.mean(v)), 2) for s, v in psnr.items()}

    # 2. close-up hands (does a hand detailer have anything to work with?)
    hrows = [[Image.fromarray(a) for a in R.decode(R.gen(HANDS, seed=sd))] for sd in (0, 1)]
    out["hands_closeup.jpg"] = _sheet(hrows, [[p.replace("a close-up ", "")[:44] for p in HANDS]] * 2, cell=384)

    # 3. training-cache audit: how many images have people, how many people, how big are the heads
    random.seed(0); aud = {}
    for s in AUDIT:
        parts = sorted(glob.glob(f"/cache/v2/{s}_512_s*.pt"))
        if not parts:
            continue
        d = torch.load(parts[0], map_location="cpu")
        idx = torch.randperm(len(d["Z"]))[:audit_n]
        arr = R.decode(d["Z"][idx].float().cuda() / R.lat_std)
        ppl = R.people(arr)
        cnt = [len(p) for p in ppl]
        heads = [max(h["head"][2] for h in p) / 512 for p in ppl if p]
        allh = [h["head"][2] / 512 for p in ppl for h in p]
        n = len(cnt)
        aud[s] = {"n": n, "with_person": round(sum(c > 0 for c in cnt) / n, 3),
                  "one": round(sum(c == 1 for c in cnt) / n, 3), "two": round(sum(c == 2 for c in cnt) / n, 3),
                  "three_plus": round(sum(c >= 3 for c in cnt) / n, 3),
                  "largest_head_lt10pct": round(sum(h < 0.10 for h in heads) / n, 3),
                  "largest_head_10_20pct": round(sum(0.10 <= h < 0.20 for h in heads) / n, 3),
                  "largest_head_ge20pct": round(sum(h >= 0.20 for h in heads) / n, 3),
                  "all_heads_median_frac": round(float(np.median(allh)), 3) if allh else None}
        print(s, aud[s], flush=True)
        del d
    rep["cache_audit"] = aud
    out["diag.json"] = json.dumps(rep, indent=1).encode()
    return out


def _detail_one(R, im, prompt, strength, seed, max_frac=0.30, max_heads=3, res=512, cfg=4.5, min_box=0.4):
    """Regenerate each small head as a 512px close-up and paste it back with a feathered mask."""
    import numpy as np
    from PIL import Image, ImageFilter, ImageDraw
    W = im.width
    ppl = sorted(R.people([np.asarray(im)])[0], key=lambda p: -p["head"][2])
    out, boxes = im.copy(), []
    # only people who are a real subject (box at least 40% of the image height): background figures and
    # near-invisible heads get worse, not better, when regenerated
    todo = [q for q in ppl if 0.04 < q["head"][2] / W < max_frac and (q["box"][3] - q["box"][1]) >= min_box * im.height]
    for k, p in enumerate(todo[:max_heads]):
        cx, cy, hs = p["head"]
        side = int(min(W, max(64, 2.6 * hs)))
        if any(q is not p and abs(q["head"][0] - cx) < side / 2 and abs(q["head"][1] - cy) < side / 2 for q in ppl):
            side = int(max(64, 1.8 * hs))                    # another head nearby: tighter crop so no second face is invented
        # keep the head centred even at the image border (edge-pad instead of shifting the crop): with the head
        # off-centre the close-up prompt paints a second, centred face
        x0, y0, pd = int(cx - side / 2), int(cy - side * 0.45), side
        big = Image.fromarray(np.pad(np.asarray(out), ((pd, pd), (pd, pd), (0, 0)), mode="edge"))
        crop = big.crop((x0 + pd, y0 + pd, x0 + pd + side, y0 + pd + side)).resize((res, res), Image.BICUBIC)
        z = R.gen([f"close-up portrait photo, detailed face, sharp focus, {prompt}"], seed=seed + 1 + k,
                  init=R.encode([crop]), strength=strength, res=res, cfg=cfg)
        new = Image.fromarray(R.decode(z)[0]).resize((side, side), Image.LANCZOS)
        m = Image.new("L", (side, side), 0); ins = int(side * 0.12)
        ImageDraw.Draw(m).ellipse((ins, ins, side - ins, side - ins), fill=255)
        m = m.filter(ImageFilter.GaussianBlur(side * 0.07))
        out.paste(new, (x0, y0), m); boxes.append((x0, y0, side))
    return out, boxes


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def detail(mdl: str, seed: int = 0, strengths: str = "0.6,0.8", res: int = 512):
    import json
    from PIL import Image
    R = Rig(mdl)
    base = [Image.fromarray(a) for a in R.decode(R.gen(HUMANS, seed=seed, res=res))]
    ss = [float(s) for s in strengths.split(",")]
    rows, labels, info = [base], [[p[:44] for p in HUMANS]], {}
    for s in ss:
        row = []
        for i, (im, p) in enumerate(zip(base, HUMANS)):
            o, boxes = _detail_one(R, im, p, s, seed, res=res)
            row.append(o); info.setdefault(p, {})[str(s)] = boxes
        rows.append(row); labels.append([f"detailer strength {s}"] * len(base))
    # zoomed view of the detailed region (first head) so the difference is visible
    zr, zl = [], []
    for r_i, row in enumerate(rows):
        z = []
        for i, p in enumerate(HUMANS):
            b = info[p][str(ss[-1])]
            z.append(row[i].crop((b[0][0], b[0][1], b[0][0] + b[0][2], b[0][1] + b[0][2])) if b else row[i])
        zr.append(z); zl.append([("base" if r_i == 0 else f"strength {ss[r_i - 1]}") + " (zoom)"] * len(HUMANS))
    t = "" if res == 512 else f"_{res}"
    return {f"detailer{t}.jpg": _sheet(rows, labels, cell=384), f"detailer{t}_zoom.jpg": _sheet(zr, zl, cell=384),
            f"detailer{t}.json": json.dumps(info, indent=1).encode(),
            **{f"detailer{t}_{i:02d}.png": _png(rows[-1][i]) for i in range(len(HUMANS))}}


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def detail2(mdl: str, seed: int = 0, strengths: str = "0.45,0.6", res: int = 768, cfg: float = 3.5):
    """Face detailer on the GROUP reference set: every head up to 30% of the image is regenerated as a
    res-px close-up (img2img) and pasted back. Sheets: full images and a zoom on the first two heads."""
    from PIL import Image
    R = Rig(mdl)
    prompts = [p for p, _ in GROUP]
    base = []
    for j in range(0, len(prompts), 10):
        base += [Image.fromarray(a) for a in R.decode(R.gen(prompts[j:j + 10], seed=seed + j, res=res))]
    ss = [float(x) for x in strengths.split(",")]
    rows, boxes = [base], None
    for s_ in ss:
        row, bx = [], []
        for im, p in zip(base, prompts):
            o, b = _detail_one(R, im, p, s_, seed, max_heads=4, res=res, cfg=cfg, min_box=0.2)
            row.append(o); bx.append(b)
        rows.append(row); boxes = bx
    names = ["base"] + [f"detailer {x}" for x in ss]
    full, zoom, fl, zl = [], [], [], []
    for i, p in enumerate(prompts):
        full.append([r[i] for r in rows]); fl.append([f"{n}: {p[:30]}" for n in names])
        for b in boxes[i][:2]:
            zoom.append([r[i].crop((max(0, b[0]), max(0, b[1]), b[0] + b[2], b[1] + b[2])) for r in rows])
            zl.append([f"{n} (head crop {b[2]}px)" for n in names])
    out = {"detail_group.jpg": _sheet(full, fl, cell=384)}
    for k in range(0, len(zoom), 12):
        out[f"detail_group_zoom{k // 12}.jpg"] = _sheet(zoom[k:k + 12], zl[k:k + 12], cell=384)
    return out


COUNT_TAG = {1: "A photo of one person. ", 2: "A photo of two people. ", 3: "A photo of three people. ",
             4: "A photo of four people. "}


@app.function(image=img, gpu="L40S", timeout=60 * 60, volumes={"/cache": vol})
def face_shard(path: str, out: str, limit: int = 0):   # M: 0 none, 1 large head, 2 medium, 3 small (under 13% of the image)
    """Annotate one cached t2i shard (Z + token ids) with a head mask on the latent grid and a person count.
    Decodes the latents, runs Keypoint R-CNN, writes a copy of the shard with
      M   (N, g, g) uint8: 1 on latent cells covered by a head no larger than 35% of the image
      CNT (N,) uint8: confident people whose box is at least 20% of the image height
    and, for every second image with 1-4 people, the count sentence prefixed to both captions."""
    import os, sys, time, torch, numpy as np
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTokenizer, AutoTokenizer
    from torchvision.models.detection import keypointrcnn_resnet50_fpn
    from hobby_image.v2 import CLIP_ID, T5_ID, CLIP_LEN, T5_LEN
    if os.path.exists(out):
        return {"out": out, "n": -1}
    t0 = time.time()
    d = torch.load(path, map_location="cpu")
    if limit:
        d = {k: (v[:limit] if torch.is_tensor(v) else v) for k, v in d.items()}
    ae = AutoencoderDC.from_pretrained("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", torch_dtype=torch.bfloat16).cuda().eval()
    sf = float(ae.config.scaling_factor)
    det = keypointrcnn_resnet50_fpn(weights="DEFAULT").cuda().eval()
    ctok, ttok = CLIPTokenizer.from_pretrained(CLIP_ID), AutoTokenizer.from_pretrained(T5_ID)
    N, g = d["Z"].shape[0], d["Z"].shape[-1]
    res = g * 32
    M = torch.zeros(N, g, g, dtype=torch.uint8); CNT = torch.zeros(N, dtype=torch.uint8)
    with torch.no_grad():
        for j in range(0, N, 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = ae.decode((d["Z"][j:j + 16].cuda().float() / sf).bfloat16()).sample.float().clamp(-1, 1)
            x = (x + 1) / 2
            for i, o in enumerate(det(list(x))):
                c = 0
                for b, s, k in zip(o["boxes"].cpu(), o["scores"].cpu(), o["keypoints"].cpu()):
                    if s < 0.8:
                        continue
                    x0, y0, x1, y1 = b.tolist()
                    c += (y1 - y0) >= 0.2 * res and s >= 0.9
                    hc = k[:5, :2].mean(0)
                    dd = lambda a, b_: float((k[a, :2] - k[b_, :2]).norm())
                    hs = max(1.6 * dd(3, 4), 3.2 * dd(1, 2), 0.55 * dd(5, 6), 0.13 * (y1 - y0))
                    if hs < 24:
                        continue                                # specks are not faces
                    lvl = 3 if hs < 0.13 * res else (2 if hs < 0.26 * res else 1)   # small / medium / large head
                    r = 0.6 * hs
                    a0, a1 = int(max(0, (hc[0] - r) // 32)), int(min(g - 1, (hc[0] + r) // 32))
                    b0, b1 = int(max(0, (hc[1] - r) // 32)), int(min(g - 1, (hc[1] + r) // 32))
                    M[j + i, b0:b1 + 1, a0:a1 + 1] = torch.maximum(M[j + i, b0:b1 + 1, a0:a1 + 1], torch.tensor(lvl, dtype=torch.uint8))
                CNT[j + i] = min(c, 255)
    # count sentence in front of both captions for every second image with 1-4 people
    # the detector miscounts (a silhouetted couple came back as one person), so only tag when the caption
    # does not disagree: no plural or number word for one person, no other number or crowd word for 2-4
    import re
    num = {1: "one", 2: "two", 3: "three", 4: "four"}
    plural = re.compile(r"\b(two|three|four|five|six|several|many|couple|pair|both|group|crowd|people|men|women|"
                        r"children|kids|boys|girls|friends|family|team|colleagues|coworkers|players|dancers)\b", re.I)
    cand = [i for i in range(N) if int(CNT[i]) in COUNT_TAG and i % 2 == 0]
    idx = []
    for j in range(0, len(cand), 2000):
        ii = cand[j:j + 2000]
        for i, t in zip(ii, ttok.batch_decode(d["TA"][torch.tensor(ii)].long(), skip_special_tokens=True)):
            c = int(CNT[i])
            if c == 1:
                ok = not plural.search(t)
            else:
                other = [w for k_, w in num.items() if k_ != c] + ["five", "six", "several", "many", "crowd", "group"]
                ok = not re.search(r"\b(" + "|".join(other) + r")\b", t, re.I)
                ok = ok and not (c != 2 and re.search(r"\b(couple|pair|both)\b", t, re.I))
            if ok:
                idx.append(i)
    for j in range(0, len(idx), 2000):
        ii = idx[j:j + 2000]; it = torch.tensor(ii)
        for kc, kt in (("CA", "TA"), ("CB", "TB")):
            txt = ttok.batch_decode(d[kt][it].long(), skip_special_tokens=True)
            txt = [COUNT_TAG[int(CNT[i])] + t for i, t in zip(ii, txt)]
            d[kc][it] = ctok(txt, padding="max_length", max_length=CLIP_LEN, truncation=True,
                             return_tensors="pt").input_ids.to(d[kc].dtype)
            d[kt][it] = ttok(txt, padding="max_length", max_length=T5_LEN, truncation=True,
                             return_tensors="pt").input_ids.to(d[kt].dtype)
    ex = ttok.decode(d["TA"][idx[0]].long(), skip_special_tokens=True)[:160] if idx else ""
    d["M"], d["CNT"] = M, CNT
    torch.save(d, out + ".tmp"); os.replace(out + ".tmp", out); vol.commit()
    hist = {str(c): int((CNT == c).sum()) for c in range(5)}; hist["5+"] = int((CNT >= 5).sum())
    r = {"out": out, "n": N, "sec": round(time.time() - t0), "with_face": float((M.flatten(1).sum(1) > 0).float().mean()),
         "face_cells": float((M > 0).float().mean()), "lvl_cells": [float((M == v).float().mean()) for v in (1, 2, 3)], "tagged": len(idx), "counts": hist, "ex": ex}
    print(r, flush=True)
    return r


def _png(im):
    import io
    b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def bestof(mdl: str, n: int = 4, seed: int = 0, strength: float = 0.7):
    import json
    from PIL import Image, ImageDraw
    R = Rig(mdl)
    rows, labels, info = [], [], {}
    for p, want in MULTI:
        ims = [Image.fromarray(a) for s in range(n) for a in R.decode(R.gen([p], seed=seed + s))]
        import numpy as np
        det = [[q for q in ppl if (q["box"][3] - q["box"][1]) > 0.1 * 512] for ppl in R.people([np.asarray(i) for i in ims], thr=0.6)]
        cnt = [len(x) for x in det]
        # right count first, then the seed whose smallest person is largest (bigger faces survive the autoencoder)
        pick = max(range(n), key=lambda i: (-abs(cnt[i] - want), min([q["box"][3] - q["box"][1] for q in det[i]], default=0)))
        final, _ = _detail_one(R, ims[pick], p, strength, seed + pick)
        row = []
        for i, im in enumerate(ims):
            im = im.copy()
            if i == pick:
                ImageDraw.Draw(im).rectangle((0, 0, 511, 511), outline=(0, 255, 0), width=8)
            row.append(im)
        rows.append(row + [final]); labels.append([f"seed {i}: {c} people (want {want})" for i, c in enumerate(cnt)] + ["picked + face detailer"])
        info[p] = {"want": want, "counts": cnt, "picked": pick}
        print(p, info[p], flush=True)
    return {"bestof.jpg": _sheet(rows, labels, cell=384), "bestof.json": json.dumps(info, indent=1).encode()}


@app.function(image=img, gpu="H100", timeout=60 * 60, volumes={"/cache": vol},
              secrets=[modal.Secret.from_name("huggingface")])
def ref(mdl: str, res: int = 768, seed: int = 0, n_pref: int = 400):
    """Fixed-seed reference sheets (humans, mid-distance / groups, objects) with zoomed head crops, person-count
    accuracy, and PickScore on the sheets and on `n_pref` PartiPrompts."""
    import json, random, numpy as np, torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModel
    R = Rig(mdl)

    def gen(prompts, sd):
        ims = []
        for j in range(0, len(prompts), 10):
            ims += [Image.fromarray(a) for a in R.decode(R.gen(prompts[j:j + 10], seed=sd + j, res=res))]
        return ims

    proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pm = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").cuda().eval()

    def pick(ims, prompts):
        sc = []
        with torch.no_grad():
            for j in range(0, len(ims), 32):
                x = proc(images=ims[j:j + 32], text=prompts[j:j + 32], padding=True, truncation=True, max_length=77,
                         return_tensors="pt").to("cuda")
                o = pm(**x)
                ie = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
                te = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
                sc += (pm.logit_scale.exp() * (ie * te).sum(-1)).float().cpu().tolist()
        return sc

    def rows5(ims, labs):
        return [ims[j:j + 5] for j in range(0, len(ims), 5)], [labs[j:j + 5] for j in range(0, len(labs), 5)]

    out, rep = {}, {"model": mdl, "res": res, "seed": seed}
    sets = {"humans": (HUMANS, None), "group": ([p for p, _ in GROUP], [c for _, c in GROUP]), "objects": (OBJECTS, None)}
    for name, (prompts, want) in sets.items():
        ims = gen(prompts, seed)
        ps = pick(ims, prompts)
        rep[name] = {"pickscore": round(float(np.mean(ps)), 3)}
        r, l = rows5(ims, [p[:60] for p in prompts])
        out[f"{name}.jpg"] = _sheet(r, l, cell=512)
        if name == "objects":
            continue
        ppl = [[q for q in p if (q["box"][3] - q["box"][1]) > 0.1 * res] for p in R.people([np.asarray(i) for i in ims], thr=0.6)]
        zoom, zl, heads = [], [], []
        for im, p in zip(ims, ppl):
            if not p:
                zoom.append(im); zl.append("no person found"); continue
            cx, cy, hs = max(p, key=lambda q: q["head"][2])["head"]
            side = int(max(96, 2.4 * hs)); x0, y0 = int(cx - side / 2), int(cy - side * 0.5)
            zoom.append(im.crop((x0, y0, x0 + side, y0 + side))); zl.append(f"head ~{int(hs)}px, {len(p)} people"); heads.append(hs)
        r, l = rows5(zoom, zl)
        out[f"{name}_zoom.jpg"] = _sheet(r, l, cell=384)
        rep[name]["median_head_px"] = round(float(np.median(heads)), 1) if heads else None
        rep[name]["counts"] = [len(p) for p in ppl]
        if want:
            rep[name]["want"] = want
            rep[name]["count_acc"] = round(sum(len(p) == w for p, w in zip(ppl, want)) / len(want), 3)
            for k in (1, 2, 3):
                sel = [len(p) == w for p, w in zip(ppl, want) if w == k]
                rep[name][f"count_acc_{k}"] = round(sum(sel) / len(sel), 3)
    if n_pref > 0:
        from datasets import load_dataset
        pp = [x for x in load_dataset("nateraw/parti-prompts", split="train")["Prompt"] if len(x.split()) >= 3]
        random.Random(0).shuffle(pp); pp = pp[:n_pref]
        ps = pick(gen(pp, seed + 1000), pp)
        rep["parti"] = {"n": len(pp), "pickscore": round(float(np.mean(ps)), 3),
                        "pickscore_sem": round(float(np.std(ps) / len(ps) ** 0.5), 3)}
    out["ref.json"] = json.dumps(rep, indent=1).encode()
    return out


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def facediag(mdl: str, res: int = 768):
    """Is the autoencoder or the DiT the limit for mid-distance faces?
    (1) real Pexels photos straight from the latent cache (autoencoder round trip only), zoomed on heads;
    (2) the multi-person prompts at several guidance scales / step counts, zoomed on the same heads."""
    import glob, numpy as np, torch
    from PIL import Image
    R = Rig(mdl)

    def crop(im, p):
        cx, cy, hs = p["head"]
        side = int(max(64, 2.2 * hs)); x0, y0 = int(cx - side / 2), int(cy - side / 2)
        return im.crop((x0, y0, x0 + side, y0 + side))

    out = {}
    d = torch.load(sorted(glob.glob(f"/cache/v2/pexh_{res}_s*.pt"))[0], map_location="cpu")
    arr = R.decode(d["Z"][:600].float().cuda() / R.lat_std)
    cands = []
    for a, ppl in zip(arr, R.people(arr, thr=0.9)):
        for p in ppl:
            if 50 <= p["head"][2] <= 150:
                cands.append((p["head"][2], Image.fromarray(a), p))
    cands.sort(key=lambda c: c[0])
    pick = [cands[int(i)] for i in np.linspace(0, len(cands) - 1, 20)] if cands else []
    rows = [[crop(im, p) for _, im, p in pick[j:j + 5]] for j in range(0, len(pick), 5)]
    labs = [[f"REAL photo via autoencoder, head ~{int(h)}px" for h, _, _ in pick[j:j + 5]] for j in range(0, len(pick), 5)]
    out["facediag_real.jpg"] = _sheet(rows, labs, cell=384)

    prompts = [p for p, c in GROUP if c >= 2][:5] + [GROUP[2][0], GROUP[4][0], GROUP[9][0]]
    base = [Image.fromarray(a) for a in R.decode(R.gen(prompts, seed=10, res=res))]
    ppl = R.people([np.asarray(i) for i in base], thr=0.6)
    rows, labs = [], []
    for name, kw in (("cfg 4.5, 50 steps", {}), ("cfg 3.5", {"cfg": 3.5}), ("cfg 2.5", {"cfg": 2.5}),
                     ("cfg 4.5, 100 steps", {"steps": 100})):
        ims = base if not kw else [Image.fromarray(a) for a in R.decode(R.gen(prompts, seed=10, res=res, **kw))]
        pp = ppl if not kw else R.people([np.asarray(i) for i in ims], thr=0.6)
        row, lab = [], []
        for im, p in zip(ims, pp):
            if p:
                q = max(p, key=lambda x: x["head"][2]); row.append(crop(im, q)); lab.append(f"{name}, head ~{int(q['head'][2])}px")
            else:
                row.append(im); lab.append(f"{name}, no person")
        rows.append(row); labs.append(lab)
    out["facediag_cfg.jpg"] = _sheet(rows, labs, cell=320)
    return out


# Fixed edit sheet: (prompt for the source image, instruction). Covers colour / material, add, remove, replace,
# background, style, lighting / season and edits on people.
EDITS = [
    ("a red sports car parked on a coastal road", "make the car blue"),
    ("a red sports car parked on a coastal road", "turn it into a snowy winter scene"),
    ("a wooden table with a bowl of fruit in a kitchen", "change the table to white marble"),
    ("a wooden table with a bowl of fruit in a kitchen", "add a vase of flowers on the table"),
    ("a golden retriever sitting on a lawn", "replace the dog with a cat"),
    ("a golden retriever sitting on a lawn", "add a red ball next to the dog"),
    ("a golden retriever sitting on a lawn", "make it a watercolor painting"),
    ("a living room with a grey sofa and a floor lamp", "remove the lamp"),
    ("a living room with a grey sofa and a floor lamp", "make the sofa green"),
    ("a mountain lake at noon under a clear sky", "change the time to sunset"),
    ("a mountain lake at noon under a clear sky", "make it a foggy morning"),
    ("a mountain lake at noon under a clear sky", "turn it into a pencil sketch"),
    ("a city street with a yellow taxi", "make it night time"),
    ("a city street with a yellow taxi", "make it rain"),
    ("a city street with a yellow taxi", "remove the taxi"),
    ("a portrait of a young woman with long brown hair", "give her glasses"),
    ("a portrait of a young woman with long brown hair", "change her hair to blonde"),
    ("a portrait of a young woman with long brown hair", "add a red hat"),
    ("a man in a suit walking down a busy city street", "change the suit to a yellow raincoat"),
    ("a man in a suit walking down a busy city street", "change the background to a beach"),
    ("a white cup of coffee on a wooden desk", "make the cup red"),
    ("a white cup of coffee on a wooden desk", "add a croissant on a plate beside the cup"),
    ("a white cup of coffee on a wooden desk", "replace the coffee cup with a glass of orange juice"),
    ("a small cottage in a green meadow", "make it autumn"),
    ("a small cottage in a green meadow", "add a hot air balloon in the sky"),
    ("a small cottage in a green meadow", "make it look like a Van Gogh painting"),
    ("a bowl of ramen with a soft-boiled egg on a wooden table", "remove the egg"),
    ("a blue bicycle leaning against a brick wall", "paint the bicycle red"),
    ("a blue bicycle leaning against a brick wall", "change the brick wall to a wooden fence"),
    ("a snow-capped mountain reflected in a calm lake", "add a small wooden boat on the lake"),
]


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def edits(mdl: str, res: int = 512, seed: int = 0, cfg_t: float = 5.0, cfg_i: float = 1.5):
    """Edit sheet: source images are generated by the same checkpoint, then edited. Also reports how much the
    edit moved the image (mean abs pixel change; near 0 = nothing happened, very high = source not preserved)."""
    import json, numpy as np
    from PIL import Image
    R = Rig(mdl)
    rows, labels, rep = [], [], []
    for j in range(0, len(EDITS), 5):
        part = EDITS[j:j + 5]
        # same source prompt -> same source image within the sheet
        zs = R.torch.cat([R.gen([p], seed=seed + sum(map(ord, p)) % 1000, res=res) for p, _ in part])
        ze = R.edit(zs, [i for _, i in part], seed=seed + j, cfg_t=cfg_t, cfg_i=cfg_i)
        a, b = R.decode(zs), R.decode(ze)
        for k, (p, ins) in enumerate(part):
            rep.append({"source": p, "instruction": ins,
                        "mean_abs_change": round(float(np.abs(a[k].astype(np.float32) - b[k].astype(np.float32)).mean()), 1)})
        rows += [[Image.fromarray(x) for x in a], [Image.fromarray(x) for x in b]]
        labels += [[p[:60] for p, _ in part], ["-> " + i[:56] for _, i in part]]
    return {"edits.jpg": _sheet(rows, labels, cell=384), "edits.json": json.dumps(rep, indent=1).encode()}


@app.function(image=img, gpu="H100", timeout=20 * 60, volumes={"/cache": vol})
def demo(mdl: str, pairs: str, seed: int = 0, res: int = 512):
    """pairs = "prompt => instruction | prompt => instruction": generate each photo, edit it, one row per pair
    (left generated, right edited)."""
    import io
    from PIL import Image
    R = Rig(mdl)
    pp = [tuple(x.strip() for x in p.split("=>")) for p in pairs.split("|")]
    zs = R.torch.cat([R.gen([p], seed=seed + k, res=res) for k, (p, _) in enumerate(pp)])
    a, b = R.decode(zs), R.decode(R.edit(zs, [i for _, i in pp], seed=seed))
    sheet = Image.new("RGB", (2 * res + 12, len(pp) * (res + 12) - 12), "white")
    for k in range(len(pp)):
        sheet.paste(Image.fromarray(a[k]), (0, k * (res + 12))); sheet.paste(Image.fromarray(b[k]), (res + 12, k * (res + 12)))
    buf = io.BytesIO(); sheet.save(buf, format="JPEG", quality=93)
    return buf.getvalue()


TEXT_PROMPTS = [
    'a wooden sign that says "OPEN" hanging on a shop door',
    'a neon sign that reads "COFFEE" on a brick wall at night',
    'a white t-shirt with the word "HELLO" printed on it',
    'a red stop sign that says "STOP" at a street corner',
    'a birthday cake with "HAPPY BIRTHDAY" written in icing',
    'a book cover with the title "THE LAST RIVER"',
    'a chalkboard with "MENU" written at the top in a cafe',
    'a poster with the text "SUMMER SALE" in big letters',
    'a street sign that reads "MAIN ST"',
]


@app.function(image=img, gpu="H100", timeout=30 * 60, volumes={"/cache": vol})
def textdiag(mdl: str, seed: int = 0):
    """Plan step 5a. (1) Words rendered at several letter heights go through the autoencoder alone at 512, 768
    and 1024px: left original, right reconstruction, so the smallest legible height is visible. (2) What the
    current checkpoint does with nine text prompts at 768px (baseline for any text-rendering stage)."""
    import io
    from PIL import Image, ImageDraw, ImageFont
    R = Rig(mdl)
    out = {}
    sizes = [10, 14, 18, 24, 32, 44, 60, 84]                    # font size; capital letters are about 0.72 of it
    for res in (512, 768, 1024):
        im = Image.new("RGB", (res, res), (236, 232, 224))
        d = ImageDraw.Draw(im)
        d.rectangle([0, res // 2, res, res], fill=(28, 44, 78))
        y = 6
        for half, col in ((0, (20, 20, 20)), (1, (245, 240, 225))):
            y = half * (res // 2) + 6
            for s in sizes:
                if y + s > (half + 1) * (res // 2) - 2:
                    break
                f = ImageFont.load_default(size=s)
                d.text((8, y), f"{int(round(s * 0.72))}px Coffee Shop OPEN 24 Hours", font=f, fill=col)
                y += int(s * 1.25) + 2
        rec = Image.fromarray(R.decode(R.encode([im]))[0])
        pair = Image.new("RGB", (2 * res + 8, res), "white"); pair.paste(im, (0, 0)); pair.paste(rec, (res + 8, 0))
        b = io.BytesIO(); pair.save(b, format="JPEG", quality=95); out[f"text_ae_{res}.jpg"] = b.getvalue()
    ims = [Image.fromarray(a) for a in R.decode(R.gen(TEXT_PROMPTS, seed=seed, res=768))]
    out["text_gen_768.jpg"] = _sheet([ims[0:3], ims[3:6], ims[6:9]], [[p[:60] for p in TEXT_PROMPTS[j:j + 3]] for j in (0, 3, 6)], cell=512)
    return out


@app.function(image=img, gpu="H100", timeout=30 * 60, volumes={"/cache": vol})
def textgen(mdl: str, seed: int = 0, cfg_t: float = 5.0, cfg_i: float = 1.5, res: int = 512):
    """Text rendering with the glyph task (id 2): the quoted words of each prompt are rendered into the second
    panel at a default centred layout. Returns a sheet of the nine TEXT_PROMPTS for two seeds, the glyph panels,
    and the plain text-to-image result of the same checkpoint for comparison."""
    import sys
    from PIL import Image
    sys.path.insert(0, "/root/moe-lab")
    from hobby_image.glyph import glyph_panel, quoted, default_layout
    R = Rig(mdl)
    panels = [glyph_panel(default_layout(quoted(p), res), res) for p in TEXT_PROMPTS]
    zs = R.encode(panels)
    rows, labs = [panels], [["glyph panel"] * len(panels)]
    for k in range(2):
        z = R.torch.cat([R.edit(zs[j:j + 5], TEXT_PROMPTS[j:j + 5], seed=seed + k * 100 + j, cfg_t=cfg_t, cfg_i=cfg_i, task=2)
                         for j in range(0, len(TEXT_PROMPTS), 5)])
        rows.append([Image.fromarray(a) for a in R.decode(z)]); labs.append([f"glyph task, seed {seed + k}: {p[:40]}" for p in TEXT_PROMPTS])
    plain = R.torch.cat([R.gen(TEXT_PROMPTS[j:j + 5], seed=seed + j, res=res) for j in range(0, len(TEXT_PROMPTS), 5)])
    rows.append([Image.fromarray(a) for a in R.decode(plain)]); labs.append(["no glyph (plain text-to-image)"] * len(TEXT_PROMPTS))
    return {"text_glyph.jpg": _sheet(rows, labs, cell=384)}


TB_TEMPLATES = [
    'a wooden sign that says {}', 'a neon sign that reads {} on a brick wall', 'a white t-shirt with {} printed on it',
    'a poster with the text {} in big letters', 'a chalkboard with {} written on it', 'a coffee mug with {} printed on it',
    'a street sign that reads {}', 'a book cover with the title {}', 'a storefront with a sign that says {}',
    'a greeting card with {} written on the front',
]
TB_TEXTS = (
    "OPEN COFFEE HELLO PIZZA SALE EXIT BAKERY WELCOME HOTEL MARKET LOVE MUSIC SUMMER GARDEN PARKING LIBRARY DREAM "
    "ADVENTURE KITCHEN BEACH SCHOOL FRESH TAXI MUSEUM PHARMACY CINEMA FLOWERS BOOKS DANGER QUIET HAPPY WINTER ORANGE "
    "CAMPING RIVER SUNSET FOREST BREAD HONEY SILVER".split()
    + ["GOOD MORNING", "THANK YOU", "HAPPY BIRTHDAY", "MAIN STREET", "SUMMER SALE", "FRESH BREAD", "NO PARKING", "ICE CREAM",
       "BOOK CLUB", "OPEN HOUSE", "BEST DAD", "HOME SWEET", "STAY WILD", "GAME NIGHT", "NIGHT MARKET", "BLUE MOON",
       "KEEP CALM", "FIRE EXIT", "COLD DRINKS", "LAST CALL", "WELCOME HOME", "HAPPY HOUR", "FARM FRESH", "ROAD CLOSED",
       "LIVE MUSIC", "TEA ROOM", "SEA VIEW", "GIFT SHOP", "WET PAINT", "BIG SALE", "NEW YEAR", "RED LION", "OLD TOWN",
       "CITY HALL", "DOG PARK", "HOT SOUP", "MOVIE NIGHT", "GREEN TEA", "PIZZA TIME", "LUCKY DAY"]
    + ["THE LAST RIVER", "KEEP IT SIMPLE", "HOME SWEET HOME", "OPEN ALL DAY", "BEST COFFEE HERE", "MIND THE GAP",
       "LOVE YOU MOM", "FRESH EVERY DAY", "ONE DAY ONLY", "MADE WITH LOVE", "DO NOT ENTER", "HAPPY NEW YEAR",
       "LIFE IS GOOD", "FOLLOW THE SUN", "NEVER GIVE UP", "SEE YOU SOON", "BIG CITY NIGHTS", "WE ARE OPEN",
       "RISE AND SHINE", "PEACE AND QUIET"])


@app.function(image=img, gpu="H100", timeout=40 * 60, volumes={"/cache": vol})
def textbench_gen(mdl: str, mode: str = "line", seed: int = 0, cfg_t: float = 5.0, cfg_i: float = 1.5, res: int = 512):
    """100 text prompts (40 one-word, 40 two-word, 20 three-word). mode: line = each phrase on one line of the
    glyph panel; stack = one word per line (larger letters); plain = no glyph panel (text-to-image).
    Images go to /cache/textbench/{mdl}_{mode}/ with meta.json; modal_gedit.py --action ocr scores them."""
    import os, sys, json
    from PIL import Image
    sys.path.insert(0, "/root/moe-lab")
    from hobby_image.glyph import glyph_panel, default_layout
    R = Rig(mdl)
    items = [(TB_TEMPLATES[i % len(TB_TEMPLATES)].format('"' + t + '"'), t) for i, t in enumerate(TB_TEXTS)]
    d = f"/cache/textbench/{mdl}_{mode}"
    os.makedirs(d, exist_ok=True)
    ims = []
    for j in range(0, len(items), 10):
        part = items[j:j + 10]
        if mode == "plain":
            z = R.gen([p for p, _ in part], seed=seed + j, res=res)
        else:
            panels = [glyph_panel(default_layout(t.split() if mode == "stack" else [t], res), res) for _, t in part]
            z = R.edit(R.encode(panels), [p for p, _ in part], seed=seed + j, cfg_t=cfg_t, cfg_i=cfg_i, task=2)
        for k, a in enumerate(R.decode(z)):
            im = Image.fromarray(a); im.save(f"{d}/{j + k:03d}.png"); ims.append(im)
    json.dump([{"prompt": p, "text": t} for p, t in items], open(f"{d}/meta.json", "w"))
    vol.commit()
    pick = [0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]
    return {"sheet": _sheet([[ims[i] for i in pick[:6]], [ims[i] for i in pick[6:]]],
                            [[items[i][1] for i in pick[:6]], [items[i][1] for i in pick[6:]]], cell=384)}


SHOW_PROMPTS = [
    "a red fox sitting in a snowy forest, golden hour light, photo",
    "a portrait photo of an elderly fisherman with a grey beard, overcast light",
    "a bowl of ramen with a soft-boiled egg on a wooden table, top-down photo",
    "a yellow vintage car parked in front of a pastel blue house",
    "two women talking at an outdoor cafe table",
    "a lighthouse on a rocky cliff at sunset, waves crashing below",
    "a cozy reading nook with a green armchair, a floor lamp and bookshelves",
    "a hummingbird hovering next to a pink flower, macro photo",
    "a father and his son fishing on a wooden dock",
    "an astronaut riding a horse on the moon, digital art",
    "a glass teapot and two cups on a marble counter, soft window light",
    "a snow-capped mountain reflected in a calm lake at dawn",
]
SHOW_EDITS = [
    ("a red sports car parked on a coastal road, photo", "make the car blue"),
    ("a small cottage in a green meadow, photo", "make it autumn"),
    ("a portrait photo of a young woman with long brown hair", "change her hair to blonde"),
    ("a golden retriever sitting on a lawn", "replace the dog with a cat"),
    ("a living room with a grey sofa and a floor lamp", "make the sofa green"),
    ("a mountain lake at noon under a clear sky", "change the time to sunset"),
    ("a white cup of coffee on a wooden desk", "add a croissant on a plate beside the cup"),
    ("a man in a suit walking down a busy city street", "change the background to a beach"),
    ("a blue bicycle leaning against a brick wall", "paint the bicycle red"),
    ("a city street with a yellow taxi", "make it a watercolor painting"),
    ("a wooden table with a bowl of fruit in a kitchen", "change the table to white marble"),
    ("a snow-capped mountain reflected in a calm lake", "add a small wooden boat on the lake"),
]


@app.function(image=img, gpu="H100", timeout=30 * 60, volumes={"/cache": vol})
def showcase(mdl: str, seed: int = 0, cfg_t: float = 7.5, cfg_i: float = 1.2):
    """Two grids from one checkpoint, first seed, no selection: 12 text-to-image prompts at 768px, and 12
    generate-then-edit pairs at 512px (source left, edited right)."""
    import io
    from PIL import Image
    R = Rig(mdl)
    out = {}
    ims = []
    for j in range(0, len(SHOW_PROMPTS), 4):
        ims += [Image.fromarray(a) for a in R.decode(R.gen(SHOW_PROMPTS[j:j + 4], seed=seed + j, res=768))]
    g = Image.new("RGB", (4 * 768 + 3 * 8, 3 * 768 + 2 * 8), "white")
    for k, im in enumerate(ims):
        g.paste(im, ((k % 4) * 776, (k // 4) * 776))
    b = io.BytesIO(); g.save(b, format="JPEG", quality=92); out["image_grid.jpg"] = b.getvalue()
    rows, labs = [], []
    for j in range(0, len(SHOW_EDITS), 4):
        part = SHOW_EDITS[j:j + 4]
        zs = R.torch.cat([R.gen([p], seed=seed + 3 + j + k, res=512) for k, (p, _) in enumerate(part)])
        a, e = R.decode(zs), R.decode(R.edit(zs, [i for _, i in part], seed=seed + j, cfg_t=cfg_t, cfg_i=cfg_i))
        row, lab = [], []
        for k, (p_, i_) in enumerate(part):
            pair = Image.new("RGB", (2 * 512 + 6, 512), "white")
            pair.paste(Image.fromarray(a[k]), (0, 0)); pair.paste(Image.fromarray(e[k]), (518, 0))
            row.append(pair); lab.append(i_)
        rows.append(row); labs.append(lab)
    W = 4 * 1030 + 3 * 16
    g = Image.new("RGB", (W, len(rows) * (512 + 44)), "white")
    from PIL import ImageDraw, ImageFont
    d = ImageDraw.Draw(g); f = ImageFont.load_default(size=26)
    for r_, (row, lab) in enumerate(zip(rows, labs)):
        for c_, (pair, t_) in enumerate(zip(row, lab)):
            g.paste(pair, (c_ * 1046, r_ * 556)); d.text((c_ * 1046 + 4, r_ * 556 + 516), t_, font=f, fill="black")
    b = io.BytesIO(); g.save(b, format="JPEG", quality=92); out["edit_grid.jpg"] = b.getvalue()
    return out


@app.function(image=img, gpu="H100", timeout=30 * 60, volumes={"/cache": vol})
def grid(mdl: str, prompts: str, seed: int = 0, res: int = 768, cols: int = 4):
    """prompts separated by "|" -> one grid, first seed, no selection."""
    import io
    from PIL import Image
    R = Rig(mdl)
    pp = [x.strip() for x in prompts.split("|") if x.strip()]
    ims = []
    for j in range(0, len(pp), 4):
        ims += [Image.fromarray(a) for a in R.decode(R.gen(pp[j:j + 4], seed=seed + j, res=res))]
    rows = (len(ims) + cols - 1) // cols
    g = Image.new("RGB", (cols * res + (cols - 1) * 8, rows * res + (rows - 1) * 8), "white")
    for k, im in enumerate(ims):
        g.paste(im, ((k % cols) * (res + 8), (k // cols) * (res + 8)))
    b = io.BytesIO(); g.save(b, format="JPEG", quality=92)
    return b.getvalue()


@app.function(image=img, gpu="H100", timeout=30 * 60, volumes={"/cache": vol})
def textgrid(mdl: str, prompts: str, seed: int = 0, cols: int = 4, res: int = 512):
    """Prompts with the wanted words in double quotes, separated by "|". The quoted words go into the glyph panel
    one word per line (task 2). One grid, first seed, no selection."""
    import io, sys
    from PIL import Image
    sys.path.insert(0, "/root/moe-lab")
    from hobby_image.glyph import glyph_panel, quoted, default_layout
    R = Rig(mdl)
    pp = [x.strip() for x in prompts.split("|") if x.strip()]
    ims = []
    for j in range(0, len(pp), 4):
        part = pp[j:j + 4]
        panels = [glyph_panel(default_layout([w for t in quoted(p) for w in t.split()], res), res) for p in part]
        ims += [Image.fromarray(a) for a in R.decode(R.edit(R.encode(panels), part, seed=seed + j, task=2))]
    rows = (len(ims) + cols - 1) // cols
    g = Image.new("RGB", (cols * res + (cols - 1) * 8, rows * res + (rows - 1) * 8), "white")
    for k, im in enumerate(ims):
        g.paste(im, ((k % cols) * (res + 8), (k // cols) * (res + 8)))
    b = io.BytesIO(); g.save(b, format="JPEG", quality=93)
    return b.getvalue()


@app.function(image=img, gpu="H100", timeout=30 * 60, volumes={"/cache": vol})
def mixgrid(mdl: str, prompts: str, seed: int = 0, cols: int = 4, cell: int = 640):
    """Prompts separated by "|". A prompt with words in double quotes is drawn with the glyph task at 512px
    (words stacked one per line); the others are plain text-to-image at 768px. One grid, first seed."""
    import io, sys
    from PIL import Image
    sys.path.insert(0, "/root/moe-lab")
    from hobby_image.glyph import glyph_panel, quoted, default_layout
    R = Rig(mdl)
    pp = [x.strip() for x in prompts.split("|") if x.strip()]
    ims = []
    for k, p in enumerate(pp):
        q = [w for t in quoted(p) for w in t.split()]
        if q:
            z = R.edit(R.encode([glyph_panel(default_layout(q, 512), 512)]), [p], seed=seed + k, task=2)
        else:
            z = R.gen([p], seed=seed + k, res=768)
        ims.append(Image.fromarray(R.decode(z)[0]).resize((cell, cell), Image.LANCZOS))
    rows = (len(ims) + cols - 1) // cols
    g = Image.new("RGB", (cols * cell + (cols - 1) * 8, rows * cell + (rows - 1) * 8), "white")
    for k, im in enumerate(ims):
        g.paste(im, ((k % cols) * (cell + 8), (k // cols) * (cell + 8)))
    b = io.BytesIO(); g.save(b, format="JPEG", quality=93)
    return b.getvalue()


class EditMetrics:
    """The five automatic metrics of the Emu Edit test set (arXiv 2311.10089, table 2):
      clip_dir  cos(E(out) - E(in), T(output caption) - T(input caption))   did the image move the way the text did
      clip_im   cos(E(in), E(out))                                          source preserved
      clip_out  cos(E(out), T(output caption))                              result matches the target caption
      l1        mean |in - out| on [0, 1] pixels                            source preserved (lower = closer)
      dino      cos of DINO CLS features of in and out                      source preserved
    Backbones: CLIP ViT-B/32 and DINO ViT-S/16, as in the MagicBrush evaluation code. The Emu Edit paper does not
    name its backbones, so the InstructPix2Pix baseline (`--action emubench_ip2p`) is run through this same code
    to check that the numbers line up with the published ones."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPTokenizer, ViTModel
        self.torch = torch
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda().eval()
        self.tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.dino = ViTModel.from_pretrained("facebook/dino-vits16", add_pooling_layer=False).cuda().eval()

    def _img(self, u8, mean, std):
        torch = self.torch
        x = torch.from_numpy(u8).cuda().permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bicubic", antialias=True).clamp(0, 1)
        return (x - torch.tensor(mean, device="cuda")[None, :, None, None]) / torch.tensor(std, device="cuda")[None, :, None, None]

    def __call__(self, src, out, cap_in, cap_out):          # src, out: (N, H, W, 3) uint8 numpy
        torch = self.torch
        F = torch.nn.functional
        cm, cs = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        im, isd = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        with torch.no_grad():
            ie = lambda u: self.clip.visual_projection(self.clip.vision_model(pixel_values=self._img(u, cm, cs)).pooler_output).float()
            ei = ie(src)
            eo = ie(out)
            tt = lambda c: self.clip.text_projection(self.clip.text_model(**{k: v.cuda() for k, v in self.tok(
                list(c), padding=True, truncation=True, max_length=77, return_tensors="pt").items()}).pooler_output).float()
            ti, to = tt(cap_in), tt(cap_out)
            di = self.dino(pixel_values=self._img(src, im, isd)).last_hidden_state[:, 0].float()
            do = self.dino(pixel_values=self._img(out, im, isd)).last_hidden_state[:, 0].float()
            a = torch.from_numpy(src).cuda().float() / 255; b = torch.from_numpy(out).cuda().float() / 255
            return {"clip_dir": F.cosine_similarity(eo - ei, to - ti).tolist(),
                    "clip_im": F.cosine_similarity(ei, eo).tolist(),
                    "clip_out": F.cosine_similarity(eo, to).tolist(),
                    "l1": (a - b).abs().mean(dim=[1, 2, 3]).tolist(),
                    "dino": F.cosine_similarity(di, do).tolist()}


def _emu_rows(limit: int = 0):
    """Emu Edit test split as a list of dicts; limit > 0 keeps an evenly spaced subset (same rows for every model)."""
    from datasets import load_dataset
    ds = load_dataset("facebook/emu_edit_test_set", split="test")
    idx = list(range(len(ds))) if not limit or limit >= len(ds) else [round(i * (len(ds) - 1) / (limit - 1)) for i in range(limit)]
    return ds, idx


@app.function(image=img, gpu="H100", timeout=90 * 60, volumes={"/cache": vol})
def emubench(mdl: str, limit: int = 0, seed: int = 0, cfg_t: float = 5.0, cfg_i: float = 1.5, res: int = 512, bs: int = 32):
    """Emu Edit test set (3,589 real photos, 7 edit types) through the two-panel editor. Returns per-sample
    metrics and a sheet of the first few edits of each type."""
    import json, numpy as np
    from PIL import Image
    R = Rig(mdl); EM = EditMetrics()
    ds, idx = _emu_rows(limit)
    per, sheet = [], {}
    for j in range(0, len(idx), bs):
        rows = [ds[i] for i in idx[j:j + bs]]
        src = [r["image"].convert("RGB").resize((res, res), Image.LANCZOS) for r in rows]
        ins = [r["instruction"].strip() for r in rows]
        z = R.edit(R.encode(src), ins, seed=seed + j, cfg_t=cfg_t, cfg_i=cfg_i)
        out = R.decode(z); s8 = np.stack([np.asarray(s) for s in src])
        m = EM(s8, out, [r["input_caption"] for r in rows], [r["output_caption"] for r in rows])
        for k, r in enumerate(rows):
            per.append({"idx": int(r["idx"]), "task": r["task"], **{n: round(v[k], 4) for n, v in m.items()}})
            if len(sheet.setdefault(r["task"], [])) < 5:
                sheet[r["task"]].append((src[k], Image.fromarray(out[k]), ins[k]))
        if (j // bs) % 10 == 0:
            print(f"{j + len(rows)}/{len(idx)}", flush=True)
    rws, labs = [], []
    for t, items in sorted(sheet.items()):
        rws += [[a for a, _, _ in items], [b for _, b, _ in items]]
        labs += [[f"[{t}] source"] * len(items), ["-> " + i[:56] for _, _, i in items]]
    return {"per": json.dumps(per), "sheet": _sheet(rws, labs, cell=384)}


@app.function(image=img, gpu="H100", timeout=90 * 60, volumes={"/cache": vol})
def emubench_ip2p(limit: int = 1000, seed: int = 0, steps: int = 50, bs: int = 8):
    """InstructPix2Pix (published defaults: text guidance 7.5, image guidance 1.5) through the same metric code."""
    import json, torch, numpy as np
    from PIL import Image
    from diffusers import StableDiffusionInstructPix2PixPipeline
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained("timbrooks/instruct-pix2pix", torch_dtype=torch.float16,
                                                                  safety_checker=None).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    EM = EditMetrics()
    ds, idx = _emu_rows(limit)
    per = []
    for j in range(0, len(idx), bs):
        rows = [ds[i] for i in idx[j:j + bs]]
        src = [r["image"].convert("RGB").resize((512, 512), Image.LANCZOS) for r in rows]
        outs = pipe([r["instruction"].strip() for r in rows], image=src, num_inference_steps=steps, guidance_scale=7.5,
                    image_guidance_scale=1.5, generator=torch.Generator("cuda").manual_seed(seed + j)).images
        m = EM(np.stack([np.asarray(s) for s in src]), np.stack([np.asarray(o.convert("RGB")) for o in outs]),
               [r["input_caption"] for r in rows], [r["output_caption"] for r in rows])
        for k, r in enumerate(rows):
            per.append({"idx": int(r["idx"]), "task": r["task"], **{n: round(v[k], 4) for n, v in m.items()}})
        if (j // bs) % 20 == 0:
            print(f"{j + len(rows)}/{len(idx)}", flush=True)
    return {"per": json.dumps(per)}


@app.function(image=img, gpu="H100", timeout=90 * 60, volumes={"/cache": vol})
def gedit_gen(mdl: str, run: str, limit: int = 0, seed: int = 0, cfg_t: float = 5.0, cfg_i: float = 1.5, res: int = 512, bs: int = 24,
              fit: str = "squash"):
    """GEdit-Bench (English, 606 edits): edited images in the layout the official scorer expects,
    /cache/gedit/{run}/fullset/{task}/en/{key}.png. The editor is square-only, so the source is resized to
    res x res, edited, and the result resized back to the source's own aspect ratio."""
    import os, numpy as np
    from PIL import Image
    from datasets import load_dataset
    R = Rig(mdl)
    ds = load_dataset("stepfun-ai/GEdit-Bench", split="train").remove_columns(["input_image_raw"])
    idx = [i for i, l in enumerate(ds["instruction_language"]) if l == "en"]
    if limit:
        idx = idx[::max(1, len(idx) // limit)][:limit]
    sheet, n = {}, 0

    def fit_in(im):
        """fit = squash: resize to res x res. pad: keep the aspect, fill the borders by repeating the edge pixels.
        native: keep the aspect at about res*res pixels (sides are multiples of 32); the editor then runs non-square."""
        w, h = im.size
        if fit == "pad":
            s_ = res / max(w, h)
            nw, nh = max(32, round(w * s_)), max(32, round(h * s_))
            a = np.asarray(im.resize((nw, nh), Image.LANCZOS))
            l, t = (res - nw) // 2, (res - nh) // 2
            a = np.pad(a, ((t, res - nh - t), (l, res - nw - l), (0, 0)), mode="edge")
            return Image.fromarray(a), (l, t, l + nw, t + nh)
        if fit == "native":
            nw = max(256, int(round((res * res * w / h) ** 0.5 / 32)) * 32)
            nh = max(256, int(round((res * res * h / w) ** 0.5 / 32)) * 32)
            return im.resize((nw, nh), Image.LANCZOS), None
        return im.resize((res, res), Image.LANCZOS), None

    order = idx
    if fit == "native":                                         # one batch per shape
        sz = ds["input_image"] if False else None
        shp = {}
        for i in idx:
            w, h = ds[i]["input_image"].size
            shp.setdefault((round((res * res * w / h) ** 0.5 / 32), round((res * res * h / w) ** 0.5 / 32)), []).append(i)
        order = [i for k in sorted(shp) for i in shp[k]]
    j = 0
    while j < len(order):
        rows = [ds[i] for i in order[j:j + bs]]
        raw = [r["input_image"].convert("RGB") for r in rows]
        fitted = [fit_in(im) for im in raw]
        if fit == "native":                                     # cut the batch where the shape changes
            m = 1
            while m < len(fitted) and fitted[m][0].size == fitted[0][0].size:
                m += 1
            rows, raw, fitted = rows[:m], raw[:m], fitted[:m]
        src = [f[0] for f in fitted]
        out = R.decode(R.edit(R.encode(src), [r["instruction"].strip() for r in rows], seed=seed + j, cfg_t=cfg_t, cfg_i=cfg_i))
        j += len(rows)
        for k, r in enumerate(rows):
            d = f"/cache/gedit/{run}/fullset/{r['task_type']}/en"
            os.makedirs(d, exist_ok=True)
            im = Image.fromarray(out[k])
            if fitted[k][1] is not None:
                im = im.crop(fitted[k][1])
            im = im.resize(raw[k].size, Image.LANCZOS)
            im.save(f"{d}/{r['key']}.png"); n += 1
            if len(sheet.setdefault(r["task_type"], [])) < 3:
                sheet[r["task_type"]].append((src[k].resize((res, res)), Image.fromarray(out[k]).resize((res, res)), r["instruction"]))
        print(f"{n}/{len(idx)}", flush=True)
    vol.commit()
    rws, labs = [], []
    items = [(t, a, b, i) for t, v in sorted(sheet.items()) for a, b, i in v]
    for j in range(0, len(items), 6):
        part = items[j:j + 6]
        rws += [[a for _, a, _, _ in part], [b for _, _, b, _ in part]]
        labs += [[f"[{t}]" for t, _, _, _ in part], ["-> " + i[:56] for _, _, _, i in part]]
    return {"n": n, "sheet": _sheet(rws, labs, cell=384)}


def _emu_summary(per, name):
    import collections
    keys = ["clip_dir", "clip_im", "clip_out", "l1", "dino"]
    mean = lambda rows: {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys}
    by = collections.defaultdict(list)
    for r in per:
        by[r["task"]].append(r)
    lines = [f"Emu Edit test set | {name} | {len(per)} edits", f"{'':12s}" + "".join(f"{k:>10s}" for k in keys) + "         n",
             f"{'ALL':12s}" + "".join(f"{v:10.3f}" for v in mean(per).values()) + f"{len(per):10d}"]
    for t in sorted(by):
        lines.append(f"{t:12s}" + "".join(f"{v:10.3f}" for v in mean(by[t]).values()) + f"{len(by[t]):10d}")
    lines += ["", "Published (Emu Edit paper, table 2), same test set: clip_dir / clip_im / clip_out / l1 / dino",
              "  InstructPix2Pix  0.078 / 0.834 / 0.219 / 0.121 / 0.762",
              "  MagicBrush       0.090 / 0.838 / 0.222 / 0.100 / 0.776",
              "  Emu Edit         0.109 / 0.859 / 0.231 / 0.094 / 0.819"]
    return "\n".join(lines)


@app.local_entrypoint()
def main(action: str = "diag", mdl: str = "model_v2_512c", seed: int = 0, strengths: str = "0.6,0.8", n: int = 4, res: int = 512,
         n_pref: int = 400, fit: str = "squash"):
    import os
    if action == "ref":                                     # reference sheets: eval/ref/<model>_<res>/
        d = f"eval/ref/{mdl}_{res}"
        os.makedirs(d, exist_ok=True)
        for k, v in ref.remote(mdl, res, seed, n_pref).items():
            open(f"{d}/{k}", "wb").write(v)
            print("wrote", f"{d}/{k}")
            if k.endswith(".json"):
                print(v.decode())
        return
    if action == "detail2":
        d = f"eval/ref/{mdl}_{res}"
        os.makedirs(d, exist_ok=True)
        for k, v in detail2.remote(mdl, seed, strengths, res).items():
            open(f"{d}/{k}", "wb").write(v)
            print("wrote", f"{d}/{k}")
        return
    if action == "faces":                                   # pexh_<res> shards -> pexf_<res> (head mask + count tags)
        if n == 1:                                          # --n 1: quick test on 512 images of one shard
            print(face_shard.remote(f"/cache/v2/pexh_{res}_s00of16.pt", f"/cache/v2_smoke/pexf_{res}_s00of16.pt", 512))
            return
        hs = [face_shard.spawn(f"/cache/v2/pexh_{res}_s{i:02d}of16.pt", f"/cache/v2/pexg_{res}_s{i:02d}of16.pt")
              for i in range(16)]
        sec = 0
        for h in hs:
            try:
                r = h.get(); sec += r.get("sec", 0); print(r)
            except Exception as e:
                print(f"FAILED: {type(e).__name__}: {str(e)[:200]}")
        print(f"~${sec / 3600 * 1.95:.1f} of GPU time")
        return
    if action == "facediag":
        d = f"eval/ref/{mdl}_{res}"
        os.makedirs(d, exist_ok=True)
        for k, v in facediag.remote(mdl, res).items():
            open(f"{d}/{k}", "wb").write(v)
            print("wrote", f"{d}/{k}")
        return
    if action == "grid":                                  # --strengths "prompt | prompt | ..." ; --fit carries the file tag
        os.makedirs("eval/demo", exist_ok=True)
        tag = fit if fit != "squash" else "grid"
        open(f"eval/demo/{mdl}_{tag}_s{seed}.jpg", "wb").write(grid.remote(mdl, strengths, seed, res if res != 512 else 768))
        print(f"wrote eval/demo/{mdl}_{tag}_s{seed}.jpg")
        return
    if action == "mixgrid":                               # plain prompts and "quoted text" prompts in one grid
        os.makedirs("eval/demo", exist_ok=True)
        open(f"eval/demo/{mdl}_mix_s{seed}.jpg", "wb").write(mixgrid.remote(mdl, strengths, seed))
        print(f"wrote eval/demo/{mdl}_mix_s{seed}.jpg")
        return
    if action == "textgrid":                              # --strengths 'a sign that says "OPEN" | ...'
        os.makedirs("eval/demo", exist_ok=True)
        open(f"eval/demo/{mdl}_text_s{seed}.jpg", "wb").write(textgrid.remote(mdl, strengths, seed))
        print(f"wrote eval/demo/{mdl}_text_s{seed}.jpg")
        return
    if action == "showcase":                              # eval/demo/<model>_image_grid.jpg and _edit_grid.jpg
        os.makedirs("eval/demo", exist_ok=True)
        for k, v in showcase.remote(mdl, seed).items():
            open(f"eval/demo/{mdl}_{k}", "wb").write(v)
            print("wrote", f"eval/demo/{mdl}_{k}")
        return
    if action == "textbench":                             # --strengths "line,stack,plain": modes to generate
        os.makedirs(f"eval/text/{mdl}", exist_ok=True)
        modes = [m for m in strengths.split(",") if m in ("line", "stack", "plain")] or ["line", "stack", "plain"]
        for m, r in zip(modes, textbench_gen.starmap([(mdl, m, seed) for m in modes])):
            open(f"eval/text/{mdl}/textbench_{m}.jpg", "wb").write(r["sheet"])
            print(f"wrote eval/text/{mdl}/textbench_{m}.jpg and /cache/textbench/{mdl}_{m}/")
        return
    if action == "textgen":                               # glyph-conditioned text sheet: eval/text/<model>/text_glyph.jpg
        d = f"eval/text/{mdl}"
        os.makedirs(d, exist_ok=True)
        ct, ci = (float(x) for x in strengths.split(":")) if ":" in strengths else (5.0, 1.5)
        for k, v in textgen.remote(mdl, seed, ct, ci).items():
            open(f"{d}/{k}", "wb").write(v)
            print("wrote", f"{d}/{k}")
        return
    if action == "textdiag":                              # plan step 5a: eval/text/<model>/
        d = f"eval/text/{mdl}"
        os.makedirs(d, exist_ok=True)
        for k, v in textdiag.remote(mdl, seed).items():
            open(f"{d}/{k}", "wb").write(v)
            print("wrote", f"{d}/{k}")
        return
    if action == "demo":                                 # --strengths carries "prompt => instruction | ..."
        os.makedirs("eval/demo", exist_ok=True)
        open(f"eval/demo/{mdl}_gen_edit_s{seed}.jpg", "wb").write(demo.remote(mdl, strengths, seed))
        print(f"wrote eval/demo/{mdl}_gen_edit_s{seed}.jpg")
        return
    if action == "gedit_gen":                            # GEdit-Bench EN images -> /cache/gedit/<model>/ ; score with modal_gedit.py
        ct, ci = (float(x) for x in strengths.split(":")) if ":" in strengths else (5.0, 1.5)   # --strengths "cfg_t:cfg_i"
        run = (mdl if (ct, ci) == (5.0, 1.5) else f"{mdl}_t{ct:g}_i{ci:g}") + ("" if fit == "squash" else f"_{fit}")
        r = gedit_gen.remote(mdl, run, 0 if n == 4 else n, seed, ct, ci, 512, 24, fit)
        os.makedirs("eval/edit_bench", exist_ok=True)
        open(f"eval/edit_bench/gedit_{run}_sheet.jpg", "wb").write(r["sheet"])
        print(f"wrote {r['n']} edited images to /cache/gedit/{run} and eval/edit_bench/gedit_{run}_sheet.jpg")
        return
    if action == "emusweep":                              # guidance sweep; --strengths "cfg_t:cfg_i,..." ; --n subset size
        import json
        cfgs = [tuple(float(x) for x in c.split(":")) for c in strengths.split(",")]
        lim = 500 if n == 4 else n
        os.makedirs("eval/edit_bench", exist_ok=True)
        keys = ["clip_dir", "clip_im", "clip_out", "l1", "dino"]
        lines = [f"Emu Edit test, {lim} edits, {mdl}: text guidance / image guidance -> " + " / ".join(keys)]
        for (ct, ci), r in zip(cfgs, emubench.starmap([(mdl, lim, seed, ct, ci) for ct, ci in cfgs])):
            per = json.loads(r["per"])
            lines.append(f"  cfg_t {ct:g} cfg_i {ci:g}: " + " / ".join(f"{sum(x[k] for x in per) / len(per):.3f}" for k in keys))
            open(f"eval/edit_bench/sweep_{mdl}_t{ct:g}_i{ci:g}_sheet.jpg", "wb").write(r["sheet"])
        txt = chr(10).join(lines)
        open(f"eval/edit_bench/sweep_{mdl}.txt", "w").write(txt)
        print(txt)
        return
    if action in ("emubench", "emubench_ip2p"):          # Emu Edit test set; --n = subset size (0 = all 3,589)
        import json
        name = mdl if action == "emubench" else "instruct-pix2pix"
        lim = 0 if n == 4 else n                          # 4 is the --n default of the other actions
        r = emubench.remote(mdl, lim, seed) if action == "emubench" else emubench_ip2p.remote(lim if lim else 1000, seed)
        os.makedirs("eval/edit_bench", exist_ok=True)
        tag = f"{name}" + (f"_n{lim}" if lim else "")
        per = json.loads(r["per"])
        open(f"eval/edit_bench/{tag}_per_sample.json", "w").write(r["per"])
        txt = _emu_summary(per, name)
        open(f"eval/edit_bench/{tag}.txt", "w").write(txt)
        if "sheet" in r:
            open(f"eval/edit_bench/{tag}_sheet.jpg", "wb").write(r["sheet"])
        print(txt)
        return
    if action == "edits":                                 # edit sheet: eval/ref/<model>_edit/
        d = f"eval/ref/{mdl}_edit"
        os.makedirs(d, exist_ok=True)
        for k, v in edits.remote(mdl, res, seed).items():
            open(f"{d}/{k}", "wb").write(v)
            print("wrote", f"{d}/{k}")
        return
    os.makedirs("eval/human_fix", exist_ok=True)
    res = {"diag": lambda: diag.remote(mdl), "detail": lambda: detail.remote(mdl, seed, strengths, res),
           "bestof": lambda: bestof.remote(mdl, n, seed)}[action]()
    for k, v in res.items():
        open(f"eval/human_fix/{k}", "wb").write(v)
        print("wrote", f"eval/human_fix/{k}")
        if k.endswith(".json"):
            print(v.decode())
