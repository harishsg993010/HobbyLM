"""HobbyLM-Image v2: warm-start the 333M DiT from model_1024flux4 and fix what GenEval exposed.

What changes vs modal_dreamlite.py (see hobby_image/v2.py + the single-panel path in hobby_image/dit.py):
  * text-to-image on a SINGLE panel (no blank source panel)           -> half the tokens
  * CLIP-L + FLAN-T5-Large context (T5 projected into the CLIP width) -> composition / binding
  * aspect-preserving resize + centre crop (v1 squashed every image to a square)
  * short AND long captions per image (v1 truncated long captions at 64 CLIP tokens; GenEval-style
    prompts are short)
  * bulk of the sample views at 512px with a large batch (v1 1024 runs: batch 16)
  * EMA 0.9999, resumable state, intermediate checkpoints for mid-run GenEval

  modal run training/modal_image_v2.py --action cache --scale 0.01      # smoke-test the data path
  modal run training/modal_image_v2.py --action cache                   # full 512px cache
  modal run --detach training/modal_image_v2.py --action train --steps 60000
  modal run training/modal_image_v2.py --action status
"""
import modal

app = modal.App("hobbylm-image-v2")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
HF = modal.Secret.from_name("huggingface")

img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "numpy", "diffusers>=0.32.0", "transformers", "datasets", "pillow",
                    "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "webdataset")
       .add_local_dir("hobby_image", "/root/moe-lab/hobby_image", ignore=["__pycache__", "*.pyc"]))

DCAE = "mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers"
CDIR = "/cache/v2"

# source -> (image quota, parallel shards, sampling weight in training, P(short caption), cache GPU, minutes cap)
# Streams measured ~60 img/s per container (stream-bound), so the slow / small sources use a cheap A10G.
SOURCES = {
    "flux6m": (480_000, 16, 0.40, 0.5, "H100", 20),   # FLUX-Reason-6M, quality-filtered; long = composition, short = original
    "t2i2m":  (600_000, 12, 0.34, 0.3, "H100", 20),   # jackyhate/text-to-image-2M (512px); short = first sentence
    "coco":   (120_000, 4, 0.14, 0.5, "A10G", 40),    # real photos, human captions, the 80 COCO classes
    "blip3o": (60_000, 11, 0.05, 0.5, "A10G", 40),    # GPT-4o images incl. GenEval-STYLE prompts (disclose when reporting)
    "mj":     (100_000, 4, 0.07, 0.4, "H100", 15),    # Midjourney-v6 recap: aesthetics only, kept small (MJ-heavy runs melted objects)
    # Compositional finetune sources (GPT-4o images). Weight 0 = not in the default mix; enable with train(mix=...).
    # One shard per tar archive. echo_if is GenEval-STYLE templated prompts (counts 1-8, colours, positions):
    # disclose when reporting GenEval. None of them use GenEval 2's templates or were filtered with its judge.
    "echo_if": (80_000, 14, 0.0, 0.5, "A10G", 40),    # Echo-4o-Image instruction-following: 68k templated multi-object / count / colour / position
    "echo_sf": (48_000, 8, 0.0, 0.3, "A10G", 40),     # Echo-4o-Image surreal-fantasy: 37.5k unusual attribute / material bindings
    "sgpt":    (60_000, 10, 0.0, 0.3, "A10G", 40),    # ShareGPT-4o-Image text-to-image: 45.7k dense captions
    # Real Pexels photos, 1024px buckets (data-archetype/pexels_aesth_2_1024, Pexels licence): every caption that
    # mentions a person plus 1 in 5 of the rest. For the people / photo-fidelity finetune; cache at 768px or above.
    # NOTE pexp as cached on 2026-11-25 is 109k photos from ~1/6 of the tars with an over-matching people filter
    # (in effect a general real-photo pool). pexh is the people-only pass over every tar.
    "pexp":    (260_000, 16, 0.0, 0.3, "H100", 60),
    "pexh":    (260_000, 16, 0.0, 0.3, "H100", 60),
    "pexg":    (260_000, 16, 0.0, 0.3, "H100", 60),   # as pexf, mask levels 1 large / 2 medium / 3 small head (use --face-ws)
    "pexf":    (260_000, 16, 0.0, 0.3, "H100", 60),   # pexh + head mask "M" and count-tagged captions; made by modal_human_fix.py --action faces
}
PEOPLE_RE = (r"\b(man|woman|men|women|person|people|girl|girls|boy|boys|child|children|kid|kids|baby|toddler|couple|"
             r"friends|family|lady|guy|teen|teenager|bride|groom|player|players|worker|workers|dancer|athlete|"
             r"model|portrait|she|he|her|his)\b")
# source -> (HF dataset repo, caption file, caption key, image key, glob of the image tars)
COMP = {
    "echo_if": ("Yejy53/Echo-4o-Image", "Instruction-Following-Image/Instruction-Following-Image.jsonl", "instruction",
                "output_image", "Instruction-Following-Image/images/*.tar.gz"),
    "echo_sf": ("Yejy53/Echo-4o-Image", "Surrel-Fantasy-Image/conflict.jsonl", "instruction", "output_image",
                "Surrel-Fantasy-Image/images/*.tar.gz"),
    "sgpt":    ("FreedomIntelligence/ShareGPT-4o-Image", "text_to_image.json", "input_prompt", "output_image",
                "text_to_image_part_*.tar"),
}


def _first_sentence(s: str, max_words: int = 24) -> str:
    import re
    s = (s or "").strip()
    cut = re.split(r"(?<=[.!?])\s+", s, maxsplit=1)[0]
    w = cut.split()
    return " ".join(w[:max_words]) if w else s


def _iter_source(source: str, shard: int, n_shards: int):
    """Yield (image_bytes_or_PIL, caption_long, caption_short) for one shard of one source."""
    import random
    from datasets import load_dataset, Image as HFImage
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()

    def files(pattern):
        fl = sorted(fs.glob(pattern))
        return ["hf://" + f for f in fl][shard::n_shards]

    if source == "flux6m":
        ds = load_dataset("LucasFang/FLUX-Reason-6M", split="train", streaming=True)
        ds = ds.shard(num_shards=n_shards, index=shard).cast_column("image", HFImage(decode=False))
        for ex in ds:
            if (ex.get("score_image_clarity") or 0) < 7 or (ex.get("score_image_structure") or 0) < 6:
                continue
            ok = lambda k: ex.get(k) if ex.get(k) and ex.get(k) != "None" else None
            a = ok("caption_composition") or ok("caption_detail") or ok("caption_original")
            b = ok("caption_original") if (ex.get("score_original") or 0) >= 7 else None
            if a:
                yield ex["image"], a, (b or _first_sentence(a))
    elif source == "t2i2m":
        ds = load_dataset("webdataset", data_files={"train": files("datasets/jackyhate/text-to-image-2M/data_512_2M/*.tar")},
                          split="train", streaming=True)
        for ex in ds:
            a = (ex.get("json") or {}).get("prompt") or ""
            im = ex.get("jpg") or ex.get("png")
            if a and im is not None:
                yield im, a, _first_sentence(a)
    elif source == "coco":
        ds = load_dataset("parquet", data_files={"train": files("datasets/jxie/coco_captions/data/train-*.parquet")},
                          split="train", streaming=True).cast_column("image", HFImage(decode=False))
        rng = random.Random(shard)
        cur, im, caps = None, None, []

        def emit():
            c = [x.strip() for x in caps if x and x.strip()]
            rng.shuffle(c)
            return im, c[0], (c[1] if len(c) > 1 else c[0])
        for ex in ds:                                           # rows are per-caption; group by image id
            if ex["cocoid"] != cur:
                if caps:
                    yield emit()
                cur, im, caps = ex["cocoid"], ex["image"], []
            caps.append(ex["caption"])
        if caps:
            yield emit()
    elif source == "mj":
        import re
        ds = load_dataset("Photoroom/midjourney-v6-recap", split="train", streaming=True)
        ds = ds.shard(num_shards=n_shards, index=shard).cast_column("image", HFImage(decode=False))
        for ex in ds:
            a = ex.get("gemini") or ex.get("qwen3") or ex.get("llava") or ""
            b = re.split(r"\s--\w", ex.get("prompt") or "")[0].strip()       # drop MJ flags (--ar 16:9 --v 6 ...)
            b = b if len(b.split()) >= 3 and "http" not in b else ""
            if a or b:
                yield ex["image"], (a or b), (b or _first_sentence(a))
    elif source == "blip3o":
        ds = load_dataset("webdataset", data_files={"train": files("datasets/BLIP3o/BLIP3o-60k/*.tar")},
                          split="train", streaming=True)
        for ex in ds:
            im = next((ex[k] for k in ("jpg", "jpeg", "png", "webp") if ex.get(k) is not None), None)
            a = ex.get("txt") or ex.get("caption") or ""
            if isinstance(a, bytes):
                a = a.decode("utf-8", "ignore")
            if isinstance(ex.get("json"), dict):
                a = a or ex["json"].get("prompt") or ex["json"].get("caption") or ""
            if im is not None and a.strip():
                yield im, a.strip(), _first_sentence(a)
    elif source in ("pexp", "pexh"):
        # Download each tar to local disk and read it with tarfile: streaming these 1024px shards over HTTP
        # capped the encoder at 17 img/s on an H100.
        import os, re, tarfile
        from huggingface_hub import hf_hub_download, HfApi
        repo = "data-archetype/pexels_aesth_2_1024"
        if source == "pexp":
            tars = sorted(fs.glob(f"datasets/{repo}/buckets/*/shard-*.tar"))[shard::n_shards]
        else:                                                   # fs.glob returned only ~1/6 of the 625 tars
            tars = sorted(f"datasets/{repo}/{f}" for f in HfApi().list_repo_files(repo, repo_type="dataset")
                          if f.endswith(".tar"))[shard::n_shards]
        keep_other = 0.2 if source == "pexp" else 0.0
        rng, pat = random.Random(shard), re.compile(PEOPLE_RE, re.I)
        for t in tars:
            tp = hf_hub_download(repo, t.split(f"datasets/{repo}/", 1)[1], repo_type="dataset", local_dir="/tmp/pexp")
            with tarfile.open(tp) as tf:
                key, jpg, txt = None, None, None
                for m in tf:
                    if not m.isfile():
                        continue
                    k, _, ext = m.name.rpartition(".")
                    if k != key:
                        key, jpg, txt = k, None, None
                    if ext.lower() in ("jpg", "jpeg"):
                        jpg = tf.extractfile(m).read()
                    elif ext.lower() == "txt":
                        txt = tf.extractfile(m).read().decode("utf-8", "ignore").strip()
                    if jpg is not None and txt:
                        if pat.search(txt) or rng.random() < keep_other:
                            yield {"bytes": jpg}, txt, _first_sentence(txt)
                        jpg, txt = None, None
            os.remove(tp)
    elif source in COMP:
        import os, re, json, tarfile
        from huggingface_hub import hf_hub_download
        repo, meta, ck, ik, pat = COMP[source]
        tars = sorted(fs.glob(f"datasets/{repo}/{pat}"))
        assert len(tars) == n_shards, f"{source}: {len(tars)} tars but n_shards={n_shards}"
        mp = hf_hub_download(repo, meta, repo_type="dataset")
        rows = json.load(open(mp)) if meta.endswith(".json") else [json.loads(l) for l in open(mp) if l.strip()]
        caps = {os.path.basename(r[ik]): (r.get(ck) or "").strip() for r in rows}
        tp = hf_hub_download(repo, tars[shard].split(f"datasets/{repo}/", 1)[1], repo_type="dataset", local_dir="/tmp/comp")
        with tarfile.open(tp, "r:*") as tf:
            for m in tf:
                a = caps.get(os.path.basename(m.name))
                if not m.isfile() or not a:
                    continue
                if source == "sgpt":
                    if a.startswith("You are"):                 # ~3k document-layout / keyframe tasks (text-heavy pages)
                        continue
                    b = _first_sentence(a)
                else:                                           # short view without the "a photo of" template prefix
                    b = re.sub(r"^\s*a photo of\s+", "", a, flags=re.I).rstrip(". ").lower() or a
                yield {"bytes": tf.extractfile(m).read()}, a, b
        os.remove(tp)
    else:
        raise ValueError(source)


@app.function(image=img, gpu="H100", cpu=8, timeout=3 * 60 * 60, volumes={"/cache": vol}, secrets=[HF])
def cache_shard(source: str, shard: int, n_shards: int, quota: int, res: int = 512, max_minutes: float = 45.0,
                cdir: str = CDIR, sb: int = 32):
    """Encode one shard: DC-AE latents (bf16, x scaling_factor) + CLIP/T5 token ids for a long and a
    short caption. Aspect-preserving resize + centre crop. Stops at `quota` images or `max_minutes`."""
    import os, io, sys, time, torch, numpy as np
    from concurrent.futures import ThreadPoolExecutor
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTokenizer, AutoTokenizer
    from PIL import Image, ImageFile
    from hobby_image.v2 import CLIP_ID, T5_ID, CLIP_LEN, T5_LEN
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    dev = "cuda"
    out = f"{cdir}/{source}_{res}_s{shard:02d}of{n_shards}.pt"
    if os.path.exists(out):
        print(f"[{source} s{shard}] exists, skipping", flush=True)
        return {"source": source, "shard": shard, "n": -1}
    ae = AutoencoderDC.from_pretrained(DCAE, torch_dtype=torch.bfloat16).to(dev).eval()
    sf = float(ae.config.scaling_factor)
    ctok = CLIPTokenizer.from_pretrained(CLIP_ID)
    ttok = AutoTokenizer.from_pretrained(T5_ID)

    def decode(item):
        im, a, b = item
        try:
            if isinstance(im, dict):
                im = Image.open(io.BytesIO(im["bytes"]))
            im.draft("RGB", (res, res))                         # fast JPEG DCT downscale when possible
            im = im.convert("RGB")
            w, h = im.size
            # Pexels shards are ~1 megapixel buckets (short side mostly 832): allow a mild 1.23x upscale at 1024px
            lim = 0.6 if res <= 512 else (0.8 if source in ("pexp", "pexh") and res > 768 else 0.95)
            if min(w, h) < res * lim or max(w, h) / min(w, h) > 2.2:
                return None                                     # too small (above 512px: native resolution only) / extreme aspect
            s = res / min(w, h)
            nw, nh = max(res, round(w * s)), max(res, round(h * s))
            im = im.resize((nw, nh), Image.LANCZOS)
            l, t = (nw - res) // 2, (nh - res) // 2
            if source in ("pexp", "pexh") and nh > nw:
                t = (nh - res) // 4                             # portrait photos of people: crop high so heads stay in frame
            return np.asarray(im.crop((l, t, l + res, t + res)), dtype=np.uint8), a, b
        except Exception:
            return None

    Z, CA, CB, TA, TB = [], [], [], [], []

    @torch.no_grad()
    def flush(items):
        x = torch.from_numpy(np.stack([it[0] for it in items])).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = ae.encode(x).latent * sf
        Z.append(z.bfloat16().cpu())
        for caps, C, T in (([it[1] for it in items], CA, TA), ([it[2] for it in items], CB, TB)):
            C.append(ctok(caps, padding="max_length", max_length=CLIP_LEN, truncation=True,
                          return_tensors="pt").input_ids.int())
            T.append(ttok(caps, padding="max_length", max_length=T5_LEN, truncation=True,
                          return_tensors="pt").input_ids.to(torch.int16))

    t0 = time.time(); cnt = 0; group = []; example = None
    tm = {"read": 0.0, "decode": 0.0, "encode": 0.0}          # where the wall time goes
    with ThreadPoolExecutor(16) as pool:
        import queue, threading
        q = queue.Queue(1024)                                   # read / download in a thread so it overlaps the GPU encode

        def produce():
            try:
                for x in _iter_source(source, shard, n_shards):
                    q.put(x)
            except Exception as e:
                print(f"[{source} s{shard}] stream ended: {type(e).__name__}: {str(e)[:160]}", flush=True)
            q.put(None)
        threading.Thread(target=produce, daemon=True).start()
        it = iter(q.get, None)
        while cnt < quota and (time.time() - t0) < max_minutes * 60:
            try:
                t1 = time.time(); group.append(next(it)); tm["read"] += time.time() - t1
            except StopIteration:
                break
            except Exception as e:                              # corrupt sample: keep streaming
                print(f"[{source} s{shard}] stream error: {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            if len(group) >= 128:
                t1 = time.time()
                dec = [d for d in pool.map(decode, group) if d is not None]
                group = []; t2 = time.time(); tm["decode"] += t2 - t1
                for j in range(0, len(dec), sb):
                    flush(dec[j:j + sb])
                tm["encode"] += time.time() - t2
                cnt += len(dec)
                if example is None and dec:
                    example = (dec[0][1][:160], dec[0][2][:160])
                if (cnt // 128) % 40 == 0:
                    print(f"[{source} s{shard}] {cnt}/{quota} | {cnt/(time.time()-t0):.0f} img/s", flush=True)
        dec = [d for d in pool.map(decode, group) if d is not None]
        for j in range(0, len(dec), sb):
            flush(dec[j:j + sb])
        cnt += len(dec)
    if not Z:
        print(f"[{source} s{shard}] NOTHING cached", flush=True)
        return {"source": source, "shard": shard, "n": 0}
    os.makedirs(cdir, exist_ok=True)
    torch.save({"Z": torch.cat(Z), "CA": torch.cat(CA), "CB": torch.cat(CB), "TA": torch.cat(TA),
                "TB": torch.cat(TB), "sf": sf}, out)
    vol.commit()
    dt = time.time() - t0
    print(f"[{source} s{shard}] time split: " + ", ".join(f"{k} {v:.0f}s" for k, v in tm.items()), flush=True)
    print(f"[{source} s{shard}] wrote {cnt} in {dt:.0f}s ({cnt/dt:.0f} img/s) -> {out}\n   long : {example[0] if example else ''}"
          f"\n   short: {example[1] if example else ''}", flush=True)
    return {"source": source, "shard": shard, "n": cnt, "sec": round(dt), "ex": example}


EDIT_REPO = "TIGER-Lab/OmniEdit-Filtered-1.2M"                 # MIT; (source, edited, instruction) pairs, GPT-4o scored


@app.function(image=img, gpu="H100", cpu=8, timeout=3 * 60 * 60, volumes={"/cache": vol}, secrets=[HF])
def cache_edit_shard(shard: int, n_shards: int, quota: int, res: int = 512, max_minutes: float = 45.0,
                     cdir: str = CDIR, name: str = "oedit"):
    """Encode one shard of instruction-edit pairs: ZS = source latent, Z = edited (target) latent, token ids of
    the instruction (CA/TA = longest phrasing, CB/TB = shortest). Same resize + centre crop for both images."""
    import os, io, sys, time, queue, threading, torch, numpy as np
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/moe-lab")
    import pyarrow.parquet as pq
    from diffusers import AutoencoderDC
    from transformers import CLIPTokenizer, AutoTokenizer
    from huggingface_hub import hf_hub_download, HfApi
    from PIL import Image, ImageFile
    from hobby_image.v2 import CLIP_ID, T5_ID, CLIP_LEN, T5_LEN
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    Image.MAX_IMAGE_PIXELS = None
    dev = "cuda"
    out = f"{cdir}/{name}_{res}_s{shard:02d}of{n_shards}.pt"
    if os.path.exists(out):
        print(f"[{name} s{shard}] exists, skipping", flush=True)
        return {"shard": shard, "n": -1}
    ae = AutoencoderDC.from_pretrained(DCAE, torch_dtype=torch.bfloat16).to(dev).eval()
    sf = float(ae.config.scaling_factor)
    ctok = CLIPTokenizer.from_pretrained(CLIP_ID)
    ttok = AutoTokenizer.from_pretrained(T5_ID)
    import random
    files = sorted(f for f in HfApi().list_repo_files(EDIT_REPO, repo_type="dataset") if f.startswith("data/train-"))
    random.Random(0).shuffle(files)                             # the parquet files are ordered by edit task
    files = files[shard::n_shards]
    q = queue.Queue(256)

    def produce():
        try:
            for f in files:
                fp = hf_hub_download(EDIT_REPO, f, repo_type="dataset", local_dir="/tmp/oedit")
                pf = pq.ParquetFile(fp)
                for b in pf.iter_batches(batch_size=16, columns=["src_img", "edited_img", "edited_prompt_list", "task"]):
                    for r in b.to_pylist():
                        q.put(r)
                os.remove(fp)
        except Exception as e:
            print(f"[{name} s{shard}] stream ended: {type(e).__name__}: {str(e)[:160]}", flush=True)
        q.put(None)
    threading.Thread(target=produce, daemon=True).start()

    def prep(b):
        im = Image.open(io.BytesIO(b)).convert("RGB")
        w, h = im.size
        s = res / min(w, h)
        nw, nh = max(res, round(w * s)), max(res, round(h * s))
        im = im.resize((nw, nh), Image.LANCZOS)
        l, t = (nw - res) // 2, (nh - res) // 2
        return np.asarray(im.crop((l, t, l + res, t + res)), dtype=np.uint8)

    def decode(r):
        try:
            ps = [x.strip() for x in (r["edited_prompt_list"] or []) if x and x.strip()]
            a, b = r["src_img"]["bytes"], r["edited_img"]["bytes"]
            wa, ha = Image.open(io.BytesIO(a)).size; wb, hb = Image.open(io.BytesIO(b)).size
            if not ps or min(wa, ha, wb, hb) < res * 0.6 or abs(wa / ha - wb / hb) > 0.03:
                return None                                     # pair must share one aspect so the crops line up
            return prep(a), prep(b), max(ps, key=len), min(ps, key=len), r["task"]
        except Exception:
            return None

    ZS, Z, CA, CB, TA, TB, tasks = [], [], [], [], [], [], {}

    @torch.no_grad()
    def enc(arrs):
        x = torch.from_numpy(np.stack(arrs)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (ae.encode(x).latent * sf).bfloat16().cpu()

    t0 = time.time(); cnt = 0; group = []; ex = None
    it = iter(q.get, None)
    with ThreadPoolExecutor(32) as pool:
        done = False
        while not done:
            r = next(it, None)
            done = r is None or cnt >= quota or (time.time() - t0) > max_minutes * 60
            if r is not None:
                group.append(r)
            if len(group) >= 64 or (done and group):
                dec = [d for d in pool.map(decode, group) if d is not None]
                group = []
                for j in range(0, len(dec), 32):
                    it_ = dec[j:j + 32]
                    ZS.append(enc([d[0] for d in it_])); Z.append(enc([d[1] for d in it_]))
                    for caps, C, T in (([d[2] for d in it_], CA, TA), ([d[3] for d in it_], CB, TB)):
                        C.append(ctok(caps, padding="max_length", max_length=CLIP_LEN, truncation=True,
                                      return_tensors="pt").input_ids.int())
                        T.append(ttok(caps, padding="max_length", max_length=T5_LEN, truncation=True,
                                      return_tensors="pt").input_ids.to(torch.int16))
                    for d in it_:
                        tasks[d[4]] = tasks.get(d[4], 0) + 1
                cnt += len(dec)
                if ex is None and dec:
                    ex = dec[0][2][:160]
                if (cnt // 64) % 40 == 0:
                    print(f"[{name} s{shard}] {cnt}/{quota} | {cnt/(time.time()-t0):.1f} pairs/s", flush=True)
    if not Z:
        return {"shard": shard, "n": 0}
    os.makedirs(cdir, exist_ok=True)
    torch.save({"ZS": torch.cat(ZS), "Z": torch.cat(Z), "CA": torch.cat(CA), "CB": torch.cat(CB),
                "TA": torch.cat(TA), "TB": torch.cat(TB), "sf": sf}, out)
    vol.commit()
    dt = time.time() - t0
    print(f"[{name} s{shard}] wrote {cnt} pairs in {dt:.0f}s ({cnt/dt:.1f} pairs/s) -> {out} | tasks {tasks} | ex: {ex}", flush=True)
    return {"shard": shard, "n": cnt, "sec": round(dt), "tasks": tasks}


SGEDIT_REPO = "FreedomIntelligence/ShareGPT-4o-Image"         # 46k GPT-4o edits: (input image, instruction, output image)


@app.function(image=img, gpu="L40S", cpu=16, timeout=2 * 60 * 60, volumes={"/cache": vol}, secrets=[HF], ephemeral_disk=600 * 1024)
def cache_sgedit_shard(shard: int, limit: int = 0, res: int = 512, cdir: str = CDIR, name: str = "sgedit"):
    """Edit pairs from one of the ten tars of ShareGPT-4o-Image (text_and_image_to_image), in the cache_edit_shard
    format: ZS = source latent, Z = edited latent, instruction tokens (CA/TA full, CB/TB first sentence)."""
    import os, io, sys, json, time, tarfile, torch, numpy as np
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTokenizer, AutoTokenizer
    from huggingface_hub import hf_hub_download
    from PIL import Image, ImageFile
    from hobby_image.v2 import CLIP_ID, T5_ID, CLIP_LEN, T5_LEN
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    dev = "cuda"
    out = f"{cdir}/{name}_{res}_s{shard:02d}of10.pt"
    if os.path.exists(out):
        return {"shard": shard, "n": -1}
    t0 = time.time()
    rows = json.load(open(hf_hub_download(SGEDIT_REPO, "text_and_image_to_image.json", repo_type="dataset")))
    tp = hf_hub_download(SGEDIT_REPO, f"text_and_image_to_image_part_{shard}.tar", repo_type="dataset", local_dir="/tmp/sgedit")
    tf = tarfile.open(tp)
    mem = {m.name: m for m in tf if m.isfile()}
    pairs = [(r["input_image"][0], r["output_image"], r["input_prompt"].strip()) for r in rows
             if len(r.get("input_image") or []) == 1 and r["input_image"][0] in mem and r["output_image"] in mem
             and (r.get("input_prompt") or "").strip()]
    if limit:
        pairs = pairs[:limit]
    print(f"[{name} s{shard}] tar ready in {time.time()-t0:.0f}s: {len(mem)} files, {len(pairs)} pairs with both images here", flush=True)
    ae = AutoencoderDC.from_pretrained(DCAE, torch_dtype=torch.bfloat16).to(dev).eval()
    sf = float(ae.config.scaling_factor)
    ctok = CLIPTokenizer.from_pretrained(CLIP_ID)
    ttok = AutoTokenizer.from_pretrained(T5_ID)

    def prep(b):
        im = Image.open(io.BytesIO(b)).convert("RGB")
        w, h = im.size
        s_ = res / min(w, h)
        nw, nh = max(res, round(w * s_)), max(res, round(h * s_))
        im = im.resize((nw, nh), Image.LANCZOS)
        l, t = (nw - res) // 2, (nh - res) // 2
        return np.asarray(im.crop((l, t, l + res, t + res)), dtype=np.uint8), w / h

    def decode(x):
        try:
            (a, ra), (b, rb) = prep(x[0]), prep(x[1])
            if abs(ra - rb) > 0.03:
                return None                                     # pair must share one aspect so the crops line up
            return a, b, x[2], _first_sentence(x[2], 40)
        except Exception:
            return None

    @torch.no_grad()
    def enc(arrs):
        x = torch.from_numpy(np.stack(arrs)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (ae.encode(x).latent * sf).bfloat16().cpu()

    ZS, Z, CA, CB, TA, TB = [], [], [], [], [], []
    cnt = 0; ex = None
    with ThreadPoolExecutor(16) as pool:
        for j in range(0, len(pairs), 64):
            raw = [(tf.extractfile(mem[a]).read(), tf.extractfile(mem[b]).read(), ins) for a, b, ins in pairs[j:j + 64]]
            dec = [d for d in pool.map(decode, raw) if d is not None]
            for k in range(0, len(dec), 32):
                it_ = dec[k:k + 32]
                ZS.append(enc([d[0] for d in it_])); Z.append(enc([d[1] for d in it_]))
                for caps, C, T in (([d[2] for d in it_], CA, TA), ([d[3] for d in it_], CB, TB)):
                    C.append(ctok(caps, padding="max_length", max_length=CLIP_LEN, truncation=True, return_tensors="pt").input_ids.int())
                    T.append(ttok(caps, padding="max_length", max_length=T5_LEN, truncation=True, return_tensors="pt").input_ids.to(torch.int16))
            cnt += len(dec)
            if ex is None and dec:
                ex = dec[0][2][:160]
            if (j // 64) % 20 == 0:
                print(f"[{name} s{shard}] {cnt}/{len(pairs)} | {cnt/(time.time()-t0):.1f} pairs/s", flush=True)
    tf.close(); os.remove(tp)
    if not Z:
        return {"shard": shard, "n": 0}
    os.makedirs(cdir, exist_ok=True)
    torch.save({"ZS": torch.cat(ZS), "Z": torch.cat(Z), "CA": torch.cat(CA), "CB": torch.cat(CB),
                "TA": torch.cat(TA), "TB": torch.cat(TB), "sf": sf}, out)
    vol.commit()
    dt = time.time() - t0
    print(f"[{name} s{shard}] wrote {cnt} pairs in {dt:.0f}s -> {out} | ex: {ex}", flush=True)
    return {"shard": shard, "n": cnt, "sec": round(dt), "ex": ex}


GLYPH_REPO = "stzhao/AnyWord-3M"                               # LAION subset: 512px images, OCR words with polygons


@app.function(image=img, gpu="L40S", cpu=8, timeout=2 * 60 * 60, volumes={"/cache": vol}, secrets=[HF])
def cache_glyph_shard(shard: int, quota: int, res: int = 512, max_minutes: float = 45.0, cdir: str = CDIR, name: str = "glyph"):
    """Text rendering pairs from one parquet file of AnyWord-3M (LAION): Z = image latent, ZS = latent of the glyph
    panel (the image's words rendered at their own positions, hobby_image/glyph.py), M = latent cells that hold
    words. Keeps images with 1-4 confident, roughly horizontal Latin words at least 26px tall. Captions:
    CA = LAION caption + the quoted words, CB = a shorter phrasing of the same."""
    import os, io, sys, time, math, torch, numpy as np
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/moe-lab")
    import pyarrow.parquet as pq
    from diffusers import AutoencoderDC
    from transformers import CLIPTokenizer, AutoTokenizer
    from huggingface_hub import hf_hub_download, HfApi
    from PIL import Image, ImageFile
    from hobby_image.v2 import CLIP_ID, T5_ID, CLIP_LEN, T5_LEN
    from hobby_image.glyph import glyph_panel
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    dev = "cuda"
    out = f"{cdir}/{name}_{res}_s{shard:02d}of16.pt"
    if os.path.exists(out):
        return {"shard": shard, "n": -1}
    files = sorted(f for f in HfApi().list_repo_files(GLYPH_REPO, repo_type="dataset") if f.startswith("laion/") and f.endswith(".parquet"))
    t0 = time.time()
    from huggingface_hub import HfFileSystem                   # 25GB per file: read row groups over HTTP, stop at the quota
    fp = HfFileSystem().open(f"datasets/{GLYPH_REPO}/{files[shard % len(files)]}", "rb", block_size=32 * 1024 * 1024)
    print(f"[{name} s{shard}] reading {files[shard % len(files)]}", flush=True)
    ae = AutoencoderDC.from_pretrained(DCAE, torch_dtype=torch.bfloat16).to(dev).eval()
    sf = float(ae.config.scaling_factor)
    ctok = CLIPTokenizer.from_pretrained(CLIP_ID)
    ttok = AutoTokenizer.from_pretrained(T5_ID)
    g = res // 32

    def decode(r):
        try:
            anns = r["annotations"] or []
            if not anns or len(anns) > (10 if name == "glyph" else 14) or float(r.get("wm_score") or 0) > 0.5:
                return None                                     # text-heavy pages and watermarked images out
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            w, h = im.size
            if min(w, h) < res * 0.6 or max(w, h) / min(w, h) > 1.3:
                return None
            s = res / min(w, h)
            nw, nh = max(res, round(w * s)), max(res, round(h * s))
            l, t = (nw - res) // 2, (nh - res) // 2
            items = []
            for a in anns:
                tx = (a.get("text") or "").strip()
                pts = [(p[0] * s - l, p[1] * s - t) for p in a["polygon"]]
                ang = abs(math.degrees(math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])))
                x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
                x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
                good = (a.get("valid") and a.get("language") == "Latin" and (a.get("rec_score") or 0) >= 0.9
                        and 2 <= len(tx) <= 20 and tx.isascii() and any(c.isalnum() for c in tx) and ang <= 15
                        and x0 >= 0 and y0 >= 0 and x1 <= res and y1 <= res and (y1 - y0) >= (22 if name == "glyph" else 18) and (x1 - x0) >= 0.8 * (y1 - y0))
                if good:
                    items.append((tx, (int(x0), int(y0), int(x1), int(y1))))
                elif min(y1 - y0, x1 - x0) >= (36 if name == "glyph" else 48):
                    return None                                 # a large word the glyph panel cannot show: skip the image
            if not (1 <= len(items) <= (5 if name == "glyph" else 8)):
                return None
            items.sort(key=lambda it: (round(it[1][1] / 40), it[1][0]))   # reading order
            im = im.resize((nw, nh), Image.LANCZOS).crop((l, t, l + res, t + res))
            m = np.zeros((g, g), dtype=np.uint8)
            for _, (x0, y0, x1, y1) in items:
                m[max(0, y0 // 32):min(g, y1 // 32 + 1), max(0, x0 // 32):min(g, x1 // 32 + 1)] = 1
            q_ = ", ".join(f'"{tx}"' for tx, _ in items)
            cap = (r.get("caption") or "").strip()
            a_ = f"{cap}, with the text {q_}" if cap else f"an image with the text {q_}"
            b_ = f"the text {q_}" if not cap else f"{cap}. Text: {q_}"
            return np.asarray(im, dtype=np.uint8), np.asarray(glyph_panel(items, res), dtype=np.uint8), a_, b_, m
        except Exception:
            return None

    ZS, Z, CA, CB, TA, TB, M = [], [], [], [], [], [], []

    @torch.no_grad()
    def enc(arrs):
        x = torch.from_numpy(np.stack(arrs)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (ae.encode(x).latent * sf).bfloat16().cpu()

    cnt = 0; seen = 0; ex = None; t0 = time.time()
    os.makedirs("/cache/v2_samples", exist_ok=True)
    with ThreadPoolExecutor(16) as pool:
        for b in pq.ParquetFile(fp).iter_batches(batch_size=128, columns=["annotations", "caption", "wm_score", "image"]):
            rows = b.to_pylist(); seen += len(rows)
            dec = [d for d in pool.map(decode, rows) if d is not None]
            for j in range(0, len(dec), 32):
                it_ = dec[j:j + 32]
                Z.append(enc([d[0] for d in it_])); ZS.append(enc([d[1] for d in it_]))
                M.append(torch.from_numpy(np.stack([d[4] for d in it_])))
                for caps, C, T in (([d[2] for d in it_], CA, TA), ([d[3] for d in it_], CB, TB)):
                    C.append(ctok(caps, padding="max_length", max_length=CLIP_LEN, truncation=True, return_tensors="pt").input_ids.int())
                    T.append(ttok(caps, padding="max_length", max_length=T5_LEN, truncation=True, return_tensors="pt").input_ids.to(torch.int16))
            cnt += len(dec)
            if ex is None and len(dec) >= 4:
                ex = dec[0][2][:200]
                Image.fromarray(np.concatenate([np.concatenate([d[0], d[1]], axis=1) for d in dec[:4]], axis=0)).save(
                    f"/cache/v2_samples/glyph_example_s{shard:02d}.jpg")
            if (seen // 128) % 50 == 0:
                print(f"[{name} s{shard}] kept {cnt} of {seen} | {cnt/(time.time()-t0):.1f} pairs/s", flush=True)
            if cnt >= quota or (time.time() - t0) > max_minutes * 60:
                break
    if not Z:
        return {"shard": shard, "n": 0, "seen": seen}
    os.makedirs(cdir, exist_ok=True)
    torch.save({"ZS": torch.cat(ZS), "Z": torch.cat(Z), "CA": torch.cat(CA), "CB": torch.cat(CB), "TA": torch.cat(TA),
                "TB": torch.cat(TB), "M": torch.cat(M), "sf": sf}, out)
    vol.commit()
    dt = time.time() - t0
    print(f"[{name} s{shard}] wrote {cnt} pairs (of {seen} seen) in {dt:.0f}s -> {out} | ex: {ex}", flush=True)
    return {"shard": shard, "n": cnt, "seen": seen, "sec": round(dt), "ex": ex}


GRID_PROMPTS = [
    "a photo of a bench", "a photo of two dogs", "a photo of a red apple and a green cup",
    "a photo of a cat to the left of a chair", "a photo of three clocks", "a yellow school bus on a city street",
    "a professional headshot portrait of a woman, studio lighting", "a blue bicycle leaning against a brick wall",
    "a snow-capped mountain reflected in a calm lake",
]


@app.function(image=img, gpu="B200", timeout=23 * 60 * 60, volumes={"/cache": vol}, secrets=[HF],
              memory=49152, retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=10.0))
def train(out: str = "model_v2_512", init: str = "model_1024flux4", res: int = 512, steps: int = 60000,
          batch: int = 512, lr: float = 1e-4, warmup: int = 1500, ema_decay: float = 0.9999,
          save_min: float = 30.0, max_hours: float = 22.0, cache_res: int = 512, only: str = "",
          cdir: str = CDIR, hi_frac: float = 0.0, hi_cache: str = "mix_cont_1024", hi_res: int = 1024,
          hi_batch: int = 128, grid_res: int = 0, mix: str = "", hi_mix: str = "", shift: float = 1.0,
          hi2_frac: float = 0.0, hi2_res: int = 1024, hi2_batch: int = 96, hi2_mix: str = "", shift2: float = 3.0,
          edit_frac: float = 0.0, edit_res: int = 512, edit_batch: int = 256, edit_name: str = "oedit",
          face_w: float = 1.0, face_ws: str = "", edit_w: float = 1.0, edit_thr: float = 0.35,
          glyph_frac: float = 0.0, glyph_batch: int = 256, glyph_w: float = 1.0, glyph_name: str = "glyph", glyph_init: int = 0):
    """Flow-matching finetune (single panel, CLIP+T5).
    mix = "source:weight,..." overrides which cached sources are loaded and their sampling weights
    (e.g. to add the weight-0 compositional sources); empty = every source with a non-zero default weight.
    hi_frac > 0 = MIXED-RESOLUTION polish: that fraction of steps trains on the v1 high-res latent cache
    ({hi_cache}_s*.pt; captions recovered by decoding its stored CLIP ids), the rest on the 512px v2
    cache. hi_mix = "source:weight,..." takes the high-res pool from the v2 cache at {hi_res}px instead
    ({cdir}/{source}_{hi_res}_s*.pt, long + short captions), and shift > 1 applies the SD3 resolution shift
    to the timesteps of the high-res batches (sample with the same shift). hi2_* adds a SECOND high-res pool
    (e.g. 1024px on top of 768px) with its own batch size and shift. Mixed training means the finetune does not forget the short-caption / compositional data. Resumes automatically from /cache/{out}_state.pt.
    Every `save_min` minutes: writes the resumable state, an EMA inference checkpoint /cache/{out}.pt,
    a sample grid and a status json."""
    import os, sys, io, json, glob, math, time, torch
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    sys.path.insert(0, "/root/moe-lab")
    from diffusers import AutoencoderDC
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, AutoTokenizer
    from PIL import Image
    from hobby_image.dit import HobbyImageDiT, DiTConfig, count_params
    from hobby_image.v2 import TextFusion, CLIP_ID, T5_ID, encode_text, null_like, sample
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_start = time.time()

    # ---- model: warm start from v1 (or resume) ----
    state_p = f"/cache/{out}_state.pt"
    resume = os.path.exists(state_p)
    ck = torch.load(state_p if resume else f"/cache/{init}.pt", map_location="cpu", weights_only=False)
    cfg = DiTConfig(**ck["cfg_dict"])
    lat_std, sf = float(ck["lat_std"]), float(ck["sf"])
    dit = HobbyImageDiT(cfg).to(dev)
    fusion = TextFusion(1024, cfg.ctx_dim).to(dev)
    if resume:
        dit.load_state_dict(ck["raw_dit"]); fusion.load_state_dict(ck["raw_fusion"])
    else:
        dit.load_state_dict(ck["sd"])
        if "fusion" in ck:
            fusion.load_state_dict(ck["fusion"])
        if glyph_frac > 0 and glyph_init:                       # first glyph stage only: task id 2 starts from the edit task's embedding,
            with torch.no_grad():                               # it already means "read the second panel"
                dit.task_emb.weight[2].copy_(dit.task_emb.weight[1])
    params = list(dit.parameters()) + list(fusion.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.02, fused=True)
    step0 = 0
    if resume:
        for e, v in zip(ema, ck["ema"]):
            e.copy_(v.to(dev))
        opt.load_state_dict(ck["opt"]); step0 = int(ck["step"])
    del ck
    run = torch.compile(dit, dynamic=False)                    # static shapes: one graph per (batch, res); dynamic tracing breaks bicubic-AA backward
    print(f"v2 train: DiT {count_params(dit)/1e6:.0f}M + fusion {count_params(fusion)/1e6:.2f}M | res={res} "
          f"batch={batch} lr={lr} steps={steps} | {'RESUMED @ ' + str(step0) if resume else 'init ' + init} | "
          f"lat_std={lat_std:.4f}", flush=True)

    clip_tok = CLIPTokenizer.from_pretrained(CLIP_ID)
    clip = CLIPTextModel.from_pretrained(CLIP_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    t5_tok = AutoTokenizer.from_pretrained(T5_ID)
    t5 = T5EncoderModel.from_pretrained(T5_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    for m in (clip, t5):
        for p in m.parameters():
            p.requires_grad_(False)

    # ---- data: all cached shards -> GPU ----
    mixw = {k.strip(): float(v) for k, v in (kv.split(":") for kv in mix.split(",") if kv.strip())}
    names = list(mixw) if mixw else [s for s in SOURCES if SOURCES[s][2] > 0 and (not only or s in only.split(","))]
    Z, CA, CB, TA, TB, ranges, weights, pshort = [], [], [], [], [], [], [], []
    n0 = 0
    for s in names:
        parts = sorted(glob.glob(f"{cdir}/{s}_{cache_res}_s*.pt"))
        n_s = 0
        for p in parts:
            d = torch.load(p, map_location="cpu")
            Z.append(d["Z"].to(dev)); CA.append(d["CA"].to(dev)); CB.append(d["CB"].to(dev))
            TA.append(d["TA"].to(dev)); TB.append(d["TB"].to(dev)); n_s += d["Z"].shape[0]
            del d
        if n_s:
            ranges.append((n0, n_s)); weights.append(mixw.get(s, SOURCES[s][2])); pshort.append(SOURCES[s][3]); n0 += n_s
            print(f"  {s}: {n_s} images ({len(parts)} shards) weight {weights[-1]}", flush=True)
    Z = torch.cat(Z); CA = torch.cat(CA); CB = torch.cat(CB); TA = torch.cat(TA); TB = torch.cat(TB)
    Z.nan_to_num_().clamp_(-6, 6)                               # same sanitising as v1 (pre-normalisation units)
    N = Z.shape[0]
    wts = torch.tensor(weights, device=dev); wts = wts / wts.sum()
    starts = torch.tensor([r[0] for r in ranges], device=dev)
    sizes = torch.tensor([r[1] for r in ranges], device=dev)
    pshort_t = torch.tensor(pshort, device=dev)
    print(f"loaded {N} latents {tuple(Z.shape)} | cache std={Z.float().std().item():.4f} (model lat_std {lat_std:.4f}) | "
          f"{(time.time()-t_start):.0f}s", flush=True)

    # ---- optional high-res pool from the v1 cache format (ZT latents + CLIP ids; gen samples only) ----
    HZ = HC = HTA = HTB = HM = None; HN = 0
    FW = torch.tensor([1.0] + [float(x) for x in face_ws.split(",")], device=dev) if face_ws else None
    hwts = hstarts = hsizes = hpshort = None
    if hi_frac > 0 and hi_mix:                                  # high-res pool in the v2 cache format
        hmix = {k.strip(): float(v) for k, v in (kv.split(":") for kv in hi_mix.split(",") if kv.strip())}
        hz, hca, hcb, hta, htb, hr, hw, hp, hm = [], [], [], [], [], [], [], [], []
        for s in hmix:
            parts = sorted(glob.glob(f"{cdir}/{s}_{hi_res}_s*.pt")); n_s = 0
            for p in parts:
                d = torch.load(p, map_location="cpu")
                hz.append(d["Z"].to(dev)); hca.append(d["CA"].to(dev)); hcb.append(d["CB"].to(dev))
                hta.append(d["TA"].to(dev)); htb.append(d["TB"].to(dev)); n_s += d["Z"].shape[0]
                # head mask on the latent grid (face_shard in modal_human_fix.py); zeros for sources without one
                hm.append(d["M"].to(dev) if "M" in d else torch.zeros(d["Z"].shape[0], *d["Z"].shape[-2:], dtype=torch.uint8, device=dev))
                del d
            if n_s:
                hr.append((HN, n_s)); hw.append(hmix[s]); hp.append(SOURCES[s][3]); HN += n_s
                print(f"  hi {s}: {n_s} images ({len(parts)} shards) weight {hmix[s]}", flush=True)
        HZ = torch.cat(hz); HC = torch.cat(hca); HCB = torch.cat(hcb); HTA = torch.cat(hta); HTB = torch.cat(htb)
        HM = torch.cat(hm)
        del hz, hca, hcb, hta, htb, hm
        print(f"  head mask: {(HM.flatten(1).sum(1) > 0).float().mean().item():.3f} of hi images, "
              f"{(HM > 0).float().mean().item():.4f} of cells | face_w={face_w} face_ws={face_ws!r}", flush=True)
        HZ.nan_to_num_().clamp_(-6, 6)
        hwts = torch.tensor(hw, device=dev); hwts = hwts / hwts.sum()
        hstarts = torch.tensor([r[0] for r in hr], device=dev); hsizes = torch.tensor([r[1] for r in hr], device=dev)
        hpshort = torch.tensor(hp, device=dev)
        print(f"hi-res pool (v2 cache, {hi_res}px): {HN} latents {tuple(HZ.shape)} std={HZ[:20000].float().std().item():.4f} | "
              f"hi_frac={hi_frac} hi_batch={hi_batch} shift={shift} | {(time.time()-t_start):.0f}s", flush=True)
    elif hi_frac > 0:
        zs_, cs_ = [], []
        for p in sorted(glob.glob(f"/cache/{hi_cache}_s*.pt")):
            d = torch.load(p, map_location="cpu")
            g = (d["TASK"] == 0)
            zs_.append(d["ZT"][g].to(dev)); cs_.append(d["IDS"][g].int())
            del d
        HZ = torch.cat(zs_); HC = torch.cat(cs_); del zs_, cs_
        HZ.nan_to_num_().clamp_(-6, 6); HN = HZ.shape[0]
        ta, tb = [], []
        for j in range(0, HN, 20000):                           # CLIP ids -> text -> T5 ids (long + first sentence)
            txt = clip_tok.batch_decode(HC[j:j + 20000], skip_special_tokens=True)
            ta.append(t5_tok(txt, padding="max_length", max_length=96, truncation=True,
                             return_tensors="pt").input_ids.to(torch.int16))
            sh = [_first_sentence(x) for x in txt]
            tb.append((t5_tok(sh, padding="max_length", max_length=96, truncation=True, return_tensors="pt").input_ids.to(torch.int16),
                       clip_tok(sh, padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids.int()))
        HTA = torch.cat(ta).to(dev); HTB = torch.cat([x[0] for x in tb]).to(dev)
        HCB = torch.cat([x[1] for x in tb]).to(dev); HC = HC.to(dev)
        print(f"hi-res pool: {HN} latents {tuple(HZ.shape)} std={HZ[:20000].float().std().item():.4f} | "
              f"hi_frac={hi_frac} hi_batch={hi_batch} | {(time.time()-t_start):.0f}s", flush=True)

    P2 = None
    if hi2_frac > 0 and hi2_mix:                                # second high-res pool (v2 cache format)
        h2 = {k.strip(): float(v) for k, v in (kv.split(":") for kv in hi2_mix.split(",") if kv.strip())}
        z2, a2, b2, ta2, tb2, r2, w2, p2, n2, m2 = [], [], [], [], [], [], [], [], 0, []
        for s in h2:
            parts = sorted(glob.glob(f"{cdir}/{s}_{hi2_res}_s*.pt")); n_s = 0
            for p in parts:
                d = torch.load(p, map_location="cpu")
                z2.append(d["Z"].to(dev)); a2.append(d["CA"].to(dev)); b2.append(d["CB"].to(dev))
                ta2.append(d["TA"].to(dev)); tb2.append(d["TB"].to(dev)); n_s += d["Z"].shape[0]
                m2.append(d["M"].to(dev) if "M" in d else torch.zeros(d["Z"].shape[0], *d["Z"].shape[-2:], dtype=torch.uint8, device=dev))
                del d
            if n_s:
                r2.append((n2, n_s)); w2.append(h2[s]); p2.append(SOURCES[s][3]); n2 += n_s
                print(f"  hi2 {s}: {n_s} images ({len(parts)} shards) weight {h2[s]}", flush=True)
        w2 = torch.tensor(w2, device=dev)
        P2 = dict(M=torch.cat(m2), Z=torch.cat(z2), CA=torch.cat(a2), CB=torch.cat(b2), TA=torch.cat(ta2), TB=torch.cat(tb2), N=n2,
                  w=w2 / w2.sum(), st=torch.tensor([r[0] for r in r2], device=dev),
                  sz=torch.tensor([r[1] for r in r2], device=dev), ps=torch.tensor(p2, device=dev))
        del z2, a2, b2, ta2, tb2
        P2["Z"].nan_to_num_().clamp_(-6, 6)
        print(f"hi2 pool ({hi2_res}px): {n2} latents {tuple(P2['Z'].shape)} | head mask on {(P2['M'].flatten(1).sum(1) > 0).float().mean().item():.3f} of images | hi2_frac={hi2_frac} hi2_batch={hi2_batch} "
              f"shift2={shift2} | {(time.time()-t_start):.0f}s", flush=True)

    E = None
    if edit_frac > 0:                                           # instruction-edit pairs (cache_edit_shard format)
        ek = {k: [] for k in ("ZS", "Z", "CA", "CB", "TA", "TB")}
        for nm in edit_name.split(","):
            n_nm = 0
            for p in sorted(glob.glob(f"{cdir}/{nm.strip()}_{edit_res}_s*.pt")):
                d = torch.load(p, map_location="cpu")
                for k in ek:
                    ek[k].append(d[k].to(dev))
                n_nm += d["Z"].shape[0]
                del d
            print(f"  edit {nm}: {n_nm} pairs", flush=True)
        E = {k: torch.cat(v) for k, v in ek.items()}
        del ek
        E["Z"].nan_to_num_().clamp_(-6, 6); E["ZS"].nan_to_num_().clamp_(-6, 6); E["N"] = E["Z"].shape[0]
        ch_ = ((E["Z"][:8192].float() - E["ZS"][:8192].float()).abs().mean(dim=1) / lat_std > edit_thr).float().flatten(1).mean(1)
        print(f"edit pool ({edit_res}px): {E['N']} pairs | edit_frac={edit_frac} edit_batch={edit_batch} | edit_w={edit_w} thr={edit_thr}: "
              f"changed cells mean {ch_.mean().item():.3f}, pairs under 25% changed {(ch_ < 0.25).float().mean().item():.3f}, "
              f"over 75% {(ch_ > 0.75).float().mean().item():.3f}, none {(ch_ == 0).float().mean().item():.3f} | "
              f"{(time.time()-t_start):.0f}s", flush=True)

    G = None
    if glyph_frac > 0:                                          # text rendering pairs (cache_glyph_shard): ZS = glyph panel
        gk = {k: [] for k in ("ZS", "Z", "CA", "CB", "TA", "TB", "M")}
        for p in sorted(glob.glob(f"{cdir}/{glyph_name}_{edit_res}_s*.pt")):
            d = torch.load(p, map_location="cpu")
            for k in gk:
                gk[k].append(d[k].to(dev))
            del d
        G = {k: torch.cat(v) for k, v in gk.items()}
        del gk
        G["Z"].nan_to_num_().clamp_(-6, 6); G["ZS"].nan_to_num_().clamp_(-6, 6); G["N"] = G["Z"].shape[0]
        print(f"glyph pool ({edit_res}px): {G['N']} pairs | glyph_frac={glyph_frac} glyph_batch={glyph_batch} glyph_w={glyph_w} | "
              f"text cells {(G['M'] > 0).float().mean().item():.3f} | {(time.time()-t_start):.0f}s", flush=True)

    @torch.no_grad()
    def text_ctx(cids, tids):
        tm = (tids != 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ch = clip(cids).last_hidden_state
            th = t5(input_ids=tids, attention_mask=tm).last_hidden_state
        return ch.float(), th.float(), tm

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        p = (s - warmup) / max(1, steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    ae = None

    @torch.no_grad()
    def save(step, loss_avg, final=False):
        nonlocal ae
        raw = [p.detach().clone() for p in params]
        torch.save({"raw_dit": dit.state_dict(), "raw_fusion": fusion.state_dict(), "ema": [e.cpu() for e in ema],
                    "opt": opt.state_dict(), "step": step, "cfg_dict": cfg.__dict__, "lat_std": lat_std, "sf": sf},
                   state_p + ".tmp")
        os.replace(state_p + ".tmp", state_p)
        for p, e in zip(params, ema):
            p.copy_(e)
        meta = {"t5": T5_ID, "clip": CLIP_ID, "single_panel": True, "train_res": res, "init": init,
                "hi_res": hi_res if hi_frac > 0 else None, "hi_shift": shift,
                "shifts": {**({str(hi_res): shift} if hi_frac > 0 else {}), **({str(hi2_res): shift2} if P2 else {})}}
        torch.save({"sd": dit.state_dict(), "fusion": fusion.state_dict(), "cfg_dict": cfg.__dict__,
                    "lat_std": lat_std, "sf": sf, "steps": step, "v2": meta}, f"/cache/{out}.pt.tmp")
        os.replace(f"/cache/{out}.pt.tmp", f"/cache/{out}.pt")
        try:                                                    # sample grid with the EMA weights
            if ae is None:
                ae = AutoencoderDC.from_pretrained(DCAE, torch_dtype=torch.bfloat16).to(dev).eval()
            dit.eval()
            ctx, mask = encode_text(GRID_PROMPTS, clip_tok, clip, t5_tok, t5, fusion, dev)
            uctx, umask = null_like(ctx, mask)
            gres = grid_res or res
            lat = gres // 32
            z = torch.randn(len(GRID_PROMPTS), 32, lat, lat, device=dev, generator=torch.Generator(dev).manual_seed(0))
            gsh = shift2 if (P2 and gres == hi2_res) else (shift if gres > res else 1.0)
            z = sample(dit, ctx, mask, uctx, umask, z, n_steps=40, cfg=4.5, shift=gsh)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                im = ae.decode((z * lat_std / sf).bfloat16()).sample.float().clamp(-1, 1)
            arr = ((im.permute(0, 2, 3, 1) + 1) * 127.5).byte().cpu().numpy()
            grid = Image.new("RGB", (gres * 3, gres * 3))
            for i, a in enumerate(arr):
                grid.paste(Image.fromarray(a), ((i % 3) * gres, (i // 3) * gres))
            os.makedirs("/cache/v2_samples", exist_ok=True)
            grid.save(f"/cache/v2_samples/{out}_{step:06d}.jpg", quality=88)
            dit.train()
        except Exception as e:
            print(f"  [sample grid failed: {type(e).__name__}: {e}]", flush=True)
        for p, r in zip(params, raw):
            p.copy_(r)
        hrs = (time.time() - t_start) / 3600
        with open(f"/cache/{out}_status.json", "w") as f:
            json.dump({"step": step, "steps": steps, "loss": loss_avg, "hours_this_container": round(hrs, 3),
                       "final": final, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        vol.commit()
        print(f"  [ckpt] step {step} loss {loss_avg:.4f} -> /cache/{out}.pt ({hrs:.2f}h in this container)", flush=True)

    # ---- train ----
    acc, nacc, last_save, tl, last_loss, seen = 0.0, 0, time.time(), time.time(), float("nan"), 0
    step = step0
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        u = torch.rand(()).item()
        ed = E is not None and torch.rand(()).item() < edit_frac
        gl = (not ed) and G is not None and torch.rand(()).item() < glyph_frac / max(1e-6, 1 - (edit_frac if E is not None else 0.0))
        P = G if gl else E
        ed = ed or gl                                           # both are two-panel batches; task 1 = edit, 2 = glyph
        hi2 = (not ed) and P2 is not None and u < hi2_frac
        hi = (not ed) and (not hi2) and bool(HN) and u < hi2_frac + hi_frac
        sh = shift2 if hi2 else shift
        zs = None; fm = None
        if ed:                                                  # instruction-edit batch: two-panel [noisy target | source]
            B = glyph_batch if gl else edit_batch
            idx = torch.randint(0, P["N"], (B,), device=dev)
            short = (torch.rand(B, device=dev) < 0.5)
            cids = torch.where(short[:, None], P["CB"][idx], P["CA"][idx]).long()
            tids = torch.where(short[:, None], P["TB"][idx], P["TA"][idx]).long()
            zt = P["Z"][idx].float() / lat_std
            zs = P["ZS"][idx].float() / lat_std
            if gl:                                              # cells that hold the words count glyph_w times
                if glyph_w != 1.0:
                    fm = 1.0 + (glyph_w - 1.0) * (P["M"][idx] > 0).float()
            elif edit_w != 1.0:                                   # changed cells (target differs from source) count edit_w times,
                fm = 1.0 + (edit_w - 1.0) * ((zt - zs).abs().mean(dim=1) > edit_thr).float()   # so copying the source stops dominating
            zs = zs * (torch.rand(B, device=dev) >= 0.05)[:, None, None, None]   # 5% no source (image CFG)
        elif hi2:                                               # second high-res pool
            B = hi2_batch
            src = torch.multinomial(P2["w"], B, replacement=True)
            idx = P2["st"][src] + (torch.rand(B, device=dev) * P2["sz"][src]).long().clamp_max(P2["N"] - 1)
            short = (torch.rand(B, device=dev) < P2["ps"][src])
            cids = torch.where(short[:, None], P2["CB"][idx], P2["CA"][idx]).long()
            tids = torch.where(short[:, None], P2["TB"][idx], P2["TA"][idx]).long()
            zt = P2["Z"][idx].float() / lat_std
            if face_w != 1.0 or FW is not None:
                fm = FW[P2["M"][idx].long()] if FW is not None else 1.0 + (face_w - 1.0) * (P2["M"][idx] > 0).float()
        elif hi:                                                # high-res batch (v2 cache with hi_mix, else the v1 cache)
            B = hi_batch
            if hwts is not None:
                src = torch.multinomial(hwts, B, replacement=True)
                idx = hstarts[src] + (torch.rand(B, device=dev) * hsizes[src]).long().clamp_max(HN - 1)
                short = (torch.rand(B, device=dev) < hpshort[src])
            else:
                idx = torch.randint(0, HN, (B,), device=dev)
                short = (torch.rand(B, device=dev) < 0.35)
            cids = torch.where(short[:, None], HCB[idx], HC[idx]).long()
            tids = torch.where(short[:, None], HTB[idx], HTA[idx]).long()
            zt = HZ[idx].float() / lat_std
            if (face_w != 1.0 or FW is not None) and HM is not None:
                # (B, g, g) loss weight: face_w on head cells, or face_ws = "large,medium,small" by mask level
                fm = FW[HM[idx].long()] if FW is not None else 1.0 + (face_w - 1.0) * (HM[idx] > 0).float()
        else:
            B = batch
            src = torch.multinomial(wts, B, replacement=True)
            idx = starts[src] + (torch.rand(B, device=dev) * sizes[src]).long().clamp_max(N - 1)
            short = (torch.rand(B, device=dev) < pshort_t[src])
            cids = torch.where(short[:, None], CB[idx], CA[idx]).long()
            tids = torch.where(short[:, None], TB[idx], TA[idx]).long()
            zt = Z[idx].float() / lat_std
        ch, th, tm = text_ctx(cids, tids)
        zpad = torch.zeros(B, 2, zt.shape[2], zt.shape[3] * (2 if ed else 1), device=dev)
        task = torch.full((B,), (2 if gl else 1) if ed else 0, dtype=torch.long, device=dev)
        noise = torch.randn_like(zt)
        tt = torch.sigmoid(torch.randn(B, device=dev))          # logit-normal t (0 = noise, 1 = data)
        if (hi or hi2) and sh != 1.0:                           # more high-noise steps at high resolution
            sg = 1 - tt
            tt = 1 - sh * sg / (1 + (sh - 1) * sg)
        z_t = (1 - tt)[:, None, None, None] * noise + tt[:, None, None, None] * zt
        v_tgt = zt - noise
        keep = (torch.rand(B, device=dev) >= 0.1)               # 10% unconditional for CFG
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx, mask = fusion(ch, th, tm)
            ctx = ctx * keep[:, None, None]
            mask = mask | ~keep[:, None]
            if ed:                                              # loss on the left (target) panel only
                v = run(torch.cat([torch.cat([z_t, zs], dim=-1), zpad], dim=1), tt, ctx, task, mask)[..., :zt.shape[-1]]
            else:
                v = run(torch.cat([z_t, zpad], dim=1), tt, ctx, task, mask)
            err = ((v.float() - v_tgt) ** 2).mean(dim=1)       # (B, h, w)
            # face-weighted: head cells count face_w times, normalised so the loss scale stays comparable
            psl = err.mean(dim=[1, 2]) if fm is None else (err * fm).sum(dim=[1, 2]) / fm.sum(dim=[1, 2])
            loss = psl.clamp(max=4.0).mean()
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            d = min(ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, p in zip(ema, params):
                    e.lerp_(p.detach(), 1 - d)
            acc += loss.item(); nacc += 1
        step += 1; seen += B
        if step % 100 == 0:
            dt = time.time() - tl; tl = time.time()
            print(f"step {step:6d}/{steps} | loss {acc/max(1,nacc):.4f} | lr {lr_at(step):.2e} | "
                  f"{seen/dt:.0f} img/s | {(time.time()-t_start)/3600:.2f}h", flush=True)
            seen = 0
            last_loss = acc / max(1, nacc)
            if step % 500 == 0:
                acc, nacc = 0.0, 0
        hours = (time.time() - t_start) / 3600
        if time.time() - last_save > save_min * 60 or step == steps or hours > max_hours or step == step0 + 300:
            save(step, last_loss, final=(step == steps))
            last_save = time.time()
            if hours > max_hours and step < steps:
                print("max_hours reached - stopping (resumable)", flush=True)
                break
    return {"out": out, "step": step, "hours": round((time.time() - t_start) / 3600, 2)}


@app.function(image=img, timeout=10 * 60, volumes={"/cache": vol})
def status(out: str = "model_v2_512", cdir: str = CDIR):
    import os, json, glob
    r = {"shards": {}}
    for p in sorted(glob.glob(f"{cdir}/*.pt")):
        s = os.path.basename(p).split("_")[0]
        r["shards"].setdefault(s, [0, 0.0]); r["shards"][s][0] += 1; r["shards"][s][1] += os.path.getsize(p) / 1e9
    sp = f"/cache/{out}_status.json"
    r["train"] = json.load(open(sp)) if os.path.exists(sp) else None
    r["grids"] = sorted(os.listdir("/cache/v2_samples"))[-5:] if os.path.isdir("/cache/v2_samples") else []
    return r


@app.local_entrypoint()
def main(action: str = "status", scale: float = 1.0, only: str = "", out: str = "model_v2_512",
         init: str = "model_1024flux4", res: int = 512, steps: int = 60000, batch: int = 512, lr: float = 1e-4,
         max_minutes: float = 45.0, max_hours: float = 22.0, wait: int = 0, cdir: str = CDIR,
         save_min: float = 30.0, hi_frac: float = 0.0, hi_batch: int = 128, grid_res: int = 0, warmup: int = 1500,
         mix: str = "", ema_decay: float = 0.9999, gpu: str = "", hi_mix: str = "", shift: float = 1.0,
         hi_res: int = 1024, hi_cache: str = "mix_cont_1024", hi2_frac: float = 0.0, hi2_res: int = 1024,
         hi2_batch: int = 96, hi2_mix: str = "", shift2: float = 3.0, edit_frac: float = 0.0, edit_res: int = 512,
         edit_batch: int = 256, face_w: float = 1.0, face_ws: str = "", edit_w: float = 1.0, edit_thr: float = 0.35,
         glyph_frac: float = 0.0, glyph_batch: int = 256, glyph_w: float = 1.0, edit_name: str = "oedit",
         glyph_name: str = "glyph", glyph_init: int = 0):
    if action == "cache":
        handles = []
        for s, (quota, n_sh, _, _, g_, mins) in SOURCES.items():
            if (only and s not in only.split(",")) or s in ("pexf", "pexg"):
                continue
            g = gpu or g_                                       # --gpu overrides the per-source default
            n = n_sh if scale >= 0.5 else 1
            fn = cache_shard if g == "H100" else cache_shard.with_options(gpu=g)
            for i in range(n):
                handles.append((s, i, g, fn.spawn(s, i, n_sh, max(64, int(quota * scale / n)), res,
                                                  min(mins, max_minutes), cdir, 32 if g == "H100" else 16)))
        print(f"caching {len(handles)} shards ...")
        tot = 0; cost = 0.0
        for s, i, gpu, h in handles:
            try:
                r = h.get()
            except Exception as e:
                print(f"{s} s{i} FAILED: {type(e).__name__}: {str(e)[:200]}"); continue
            print({k: v for k, v in r.items() if k != "ex"})
            if r.get("n", 0) > 0:
                tot += r["n"]; cost += r.get("sec", 0) / 3600 * (3.95 if gpu == "H100" else 1.10)
        print(f"TOTAL {tot} images | ~${cost:.1f} of encode time (excludes container start-up)")
    elif action == "cache_edit":                               # --scale = fraction of a 250k-pair quota over 16 shards
        n = 16 if scale >= 0.5 else 1
        fn = cache_edit_shard.with_options(gpu=gpu or "L40S", cpu=16)   # PNG decoding is the limit, not the encoder
        hs = [fn.spawn(i, 16, max(64, int(250_000 * scale / n)), res, max_minutes, cdir) for i in range(n)]
        tot = 0; sec = 0
        for h in hs:
            try:
                r = h.get()
            except Exception as e:
                print(f"FAILED: {type(e).__name__}: {str(e)[:200]}"); continue
            print(r); tot += max(0, r.get("n", 0)); sec += r.get("sec", 0)
        print(f"TOTAL {tot} pairs | ~${sec / 3600 * 3.95:.1f} of encode time")
    elif action == "cache_sgedit":                             # ShareGPT-4o-Image editing pairs; --scale < 0.1 = one small test shard
        hs = [cache_sgedit_shard.spawn(i, 200 if scale < 0.1 else 0, res, cdir) for i in range(1 if scale < 0.1 else 10)]
        tot = 0; sec = 0
        for h in hs:
            try:
                r = h.get()
            except Exception as e:
                print(f"FAILED: {type(e).__name__}: {str(e)[:200]}"); continue
            print(r); tot += max(0, r.get("n", 0)); sec += r.get("sec", 0)
        print(f"TOTAL {tot} pairs | ~${sec / 3600 * 1.95:.1f} of GPU time")
    elif action == "cache_glyph":                              # --scale = fraction of 16 shards x 8k pairs
        n = max(1, round(16 * min(1.0, scale)))
        fn = cache_glyph_shard.with_options(gpu=gpu or "L40S")
        hs = [fn.spawn(i, 12000 if scale >= 0.06 else 300, res, max_minutes, cdir, glyph_name) for i in range(n)]
        tot = 0; sec = 0
        for h in hs:
            try:
                r = h.get()
            except Exception as e:
                print(f"FAILED: {type(e).__name__}: {str(e)[:200]}"); continue
            print(r); tot += max(0, r.get("n", 0)); sec += r.get("sec", 0)
        print(f"TOTAL {tot} pairs | ~${sec / 3600 * 1.95:.1f} of encode time")
    elif action == "train":
        kw = dict(out=out, init=init, res=res, steps=steps, batch=batch, lr=lr, max_hours=max_hours, only=only,
                  cdir=cdir, save_min=save_min, hi_frac=hi_frac, hi_batch=hi_batch, grid_res=grid_res, warmup=warmup,
                  mix=mix, ema_decay=ema_decay, hi_mix=hi_mix, shift=shift, hi_res=hi_res, hi_cache=hi_cache,
                  hi2_frac=hi2_frac, hi2_res=hi2_res, hi2_batch=hi2_batch, hi2_mix=hi2_mix, shift2=shift2,
                  edit_frac=edit_frac, edit_res=edit_res, edit_batch=edit_batch, face_w=face_w, face_ws=face_ws,
                  edit_w=edit_w, edit_thr=edit_thr, glyph_frac=glyph_frac, glyph_batch=glyph_batch, glyph_w=glyph_w,
                  edit_name=edit_name, glyph_name=glyph_name, glyph_init=glyph_init)
        if wait:
            print(train.remote(**kw))
        else:
            fc = train.spawn(**kw)
            print(f"spawned train: {fc.object_id}  (run with --detach so it survives this client)")
    elif action == "status":
        print(status.remote(out, cdir))
