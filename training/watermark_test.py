"""Watermark verification, CPU only. Embeds the HobbyLM-Image watermark in model outputs, applies common image
transformations and counts how often the detector still finds it; counts false positives on images that were
never watermarked (real photos and unmarked model outputs, also after the same transformations).

    python training/watermark_test.py            # reads eval/watermark/data, writes eval/watermark/results.{txt,json}
"""
import glob, io, json, os, random, sys, time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hobby_image.watermark import embed, detect, _trustmark    # noqa: E402

D = "eval/watermark/data"


def jpeg(q):
    def f(im):
        b = io.BytesIO(); im.save(b, format="JPEG", quality=q); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return f


def webp(q):
    def f(im):
        b = io.BytesIO(); im.save(b, format="WEBP", quality=q); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return f


def scale(s):
    return lambda im: im.resize((max(16, round(im.width * s)), max(16, round(im.height * s))), Image.LANCZOS)


def crop_center(frac):                                          # keeps `frac` of the area
    def f(im):
        k = frac ** 0.5; w, h = round(im.width * k), round(im.height * k)
        l, t = (im.width - w) // 2, (im.height - h) // 2
        return im.crop((l, t, l + w, t + h))
    return f


def crop_corner(frac):
    def f(im):
        k = frac ** 0.5
        return im.crop((0, 0, round(im.width * k), round(im.height * k)))
    return f


def noise(sigma):
    def f(im):
        a = np.asarray(im).astype(np.float32) + np.random.RandomState(0).normal(0, sigma, (im.height, im.width, 3))
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return f


def screenshot(im):                                             # shown smaller on a screen, captured, shared as JPEG
    return jpeg(80)(scale(0.6)(im))


def social(im):                                                 # downscaled to 1080 max side if larger, strong JPEG, twice
    return jpeg(70)(jpeg(75)(scale(min(1.0, 1080 / max(im.size)))(im)))


ATTACKS = [
    ("none", lambda im: im),
    ("JPEG quality 90", jpeg(90)), ("JPEG quality 75", jpeg(75)), ("JPEG quality 50", jpeg(50)), ("JPEG quality 30", jpeg(30)),
    ("WebP quality 60", webp(60)),
    ("resize to 75%", scale(0.75)), ("resize to 50%", scale(0.5)), ("resize to 25%", scale(0.25)), ("upscale to 200%", scale(2.0)),
    ("centre crop, 75% of area", crop_center(0.75)), ("centre crop, 50% of area", crop_center(0.5)),
    ("centre crop, 25% of area", crop_center(0.25)), ("corner crop, 50% of area", crop_corner(0.5)),
    ("screenshot (60% size + JPEG 80)", screenshot), ("re-shared twice (JPEG 75 then 70)", social),
    ("blur radius 1", lambda im: im.filter(ImageFilter.GaussianBlur(1))),
    ("blur radius 2", lambda im: im.filter(ImageFilter.GaussianBlur(2))),
    ("noise sigma 8", noise(8)), ("noise sigma 20", noise(20)),
    ("brightness +30%", lambda im: ImageEnhance.Brightness(im).enhance(1.3)),
    ("contrast +40%", lambda im: ImageEnhance.Contrast(im).enhance(1.4)),
    ("saturation 50%", lambda im: ImageEnhance.Color(im).enhance(0.5)),
    ("grayscale", lambda im: im.convert("L").convert("RGB")),
    ("horizontal flip", lambda im: im.transpose(Image.FLIP_LEFT_RIGHT)),
    ("rotate 5 degrees", lambda im: im.rotate(5, resample=Image.BICUBIC, expand=False)),
    ("rotate 90 degrees", lambda im: im.transpose(Image.ROTATE_90)),
    ("rotate 180 degrees", lambda im: im.transpose(Image.ROTATE_180)),
]
DEEP_ATTACKS = [                                                # checked with detect(deep=True) on a subset
    ("centre crop, 50% of area", crop_center(0.5)), ("centre crop, 40% of area", crop_center(0.4)),
    ("centre crop, 25% of area", crop_center(0.25)), ("corner crop, 50% of area", crop_corner(0.5)),
    ("centre crop to 16:9 or 9:16", lambda im: (lambda w, h: im.crop(((im.width - w) // 2, (im.height - h) // 2, (im.width - w) // 2 + w, (im.height - h) // 2 + h)))(
        *((im.width, min(im.height, round(im.width * 9 / 16))) if im.width >= im.height else (min(im.width, round(im.height * 9 / 16)), im.height)))),
    ("off-centre crop, 50% of area", lambda im: (lambda w, h: im.crop((round((im.width - w) * .3), round((im.height - h) * .7), round((im.width - w) * .3) + w, round((im.height - h) * .7) + h)))(
        round(im.width * .707), round(im.height * .707))),
    ("centre crop 50% + JPEG 75", lambda im: jpeg(75)(crop_center(0.5)(im))),
    ("centre crop 50% + rotate 90", lambda im: crop_center(0.5)(im).transpose(Image.ROTATE_90)),
]
NEG_ATTACKS = ["none", "JPEG quality 75", "resize to 50%", "centre crop, 50% of area", "screenshot (60% size + JPEG 80)"]


def main(n_pos: int = 300, n_deep: int = 40, n_deep_neg: int = 12):
    random.seed(0)
    groups = {"text-to-image 768px": sorted(glob.glob(f"{D}/t2i/*.png")),
              "text rendering 512px": sorted(glob.glob(f"{D}/model_v2_768u_stack/*.png")),
              "edit outputs, mixed sizes": sorted(glob.glob(f"{D}/gedit/**/*.png", recursive=True))}
    real = sorted(glob.glob(f"{D}/real/*"))
    pos = []
    for g, fs in groups.items():
        random.shuffle(fs)
        pos += [(g, f) for f in fs[:max(36, (n_pos - 36) // 2)]]
    print({g: sum(1 for x in pos if x[0] == g) for g in groups}, "| real photos:", len(real), flush=True)
    att = dict(ATTACKS)
    res = {"positives": {a: {"n": 0, "found": 0, "tag_ok": 0} for a, _ in ATTACKS}, "by_group": {}, "psnr": [],
           "negatives": {}, "remover": {"n": 0, "found": 0}, "deep": {a: {"n": 0, "found": 0, "decodes": 0} for a, _ in DEEP_ATTACKS},
           "deep_negatives": {"n": 0, "hobbylm": 0, "decodes": 0}}
    deep_idx = set(random.Random(1).sample(range(len(pos)), min(n_deep, len(pos))))
    t0 = time.time()
    clean = []
    for k, (g, f) in enumerate(pos):
        im = Image.open(f).convert("RGB")
        clean.append(im)
        w = embed(im)
        a_, b_ = np.asarray(im).astype(np.float32), np.asarray(w).astype(np.float32)
        res["psnr"].append(float(10 * np.log10(255 ** 2 / max(1e-6, ((a_ - b_) ** 2).mean()))))
        for name, fn in ATTACKS:
            r = detect(fn(w))
            c = res["positives"][name]; c["n"] += 1; c["found"] += r["hobbylm"]; c["tag_ok"] += (r["tag"] == "768u")
            bg = res["by_group"].setdefault(g, {}).setdefault(name, [0, 0]); bg[0] += 1; bg[1] += r["hobbylm"]
        if k in deep_idx:
            for name, fn in DEEP_ATTACKS:
                r = detect(fn(w), deep=True)
                c = res["deep"][name]; c["n"] += 1; c["found"] += r["hobbylm"]; c["decodes"] += r["decodes"]
        if k % 25 == 0:
            print(f"positives {k + 1}/{len(pos)} | {time.time() - t0:.0f}s", flush=True)
        if k == 0:
            os.makedirs("eval/watermark", exist_ok=True)
            side = Image.new("RGB", (im.width * 3 + 16, im.height), "white")
            diff = Image.fromarray((np.abs(a_ - b_) * 12).clip(0, 255).astype(np.uint8))
            for j, x in enumerate((im, w, diff)):
                side.paste(x, (j * (im.width + 8), 0))
            side.save("eval/watermark/original_watermarked_difference_x12.jpg", quality=95)
    # TrustMark's own remover (public tool): how many marks survive it
    from trustmark import TrustMark
    rm = TrustMark(verbose=False, model_type="Q", encoding_type=1, loadRemover=True)
    for im in clean[:40]:
        r = detect(rm.remove_watermark(embed(im)))
        res["remover"]["n"] += 1; res["remover"]["found"] += r["hobbylm"]
    # false positives
    for label, files in (("real photos", real), ("unmarked model outputs", [f for _, f in pos])):
        for name in NEG_ATTACKS:
            c = res["negatives"].setdefault(label, {}).setdefault(name, {"n": 0, "hobbylm": 0, "any_trustmark": 0})
            for f in files:
                r = detect(att[name](Image.open(f).convert("RGB")))
                c["n"] += 1; c["hobbylm"] += r["hobbylm"]; c["any_trustmark"] += r["present"]
        print("negatives", label, "done |", f"{time.time() - t0:.0f}s", flush=True)

    # the crop search on images that were never watermarked (many decodes per image)
    rr = random.Random(2)
    for f in rr.sample(real, min(n_deep_neg, len(real))) + rr.sample([f for _, f in pos], n_deep_neg):
        r = detect(Image.open(f).convert("RGB"), deep=True)
        c = res["deep_negatives"]; c["n"] += 1; c["hobbylm"] += r["hobbylm"]; c["decodes"] += r["decodes"]
    print("deep negatives done |", f"{time.time() - t0:.0f}s", flush=True)

    P = res["psnr"]
    L = [f"HobbyLM-Image watermark verification | TrustMark-Q, payload HLMI768u | {len(pos)} watermarked model outputs",
         f"Image change from watermarking: PSNR mean {np.mean(P):.1f} dB, min {np.min(P):.1f} dB",
         "Detector: default mode (reads the image at 0, 90, 180, 270 degrees)", "",
         f"{'transformation':38s}{'detected':>12s}{'rate':>8s}"]
    for name, _ in ATTACKS:
        c = res["positives"][name]
        L.append(f"{name:38s}{c['found']:>6d}/{c['n']:<5d}{100 * c['found'] / c['n']:7.1f}%")
    L += ["", "With the crop search, detect(deep=True):", f"{'transformation':38s}{'detected':>12s}{'rate':>8s}   mean decodes"]
    for name, _ in DEEP_ATTACKS:
        c = res["deep"][name]
        L.append(f"{name:38s}{c['found']:>6d}/{c['n']:<5d}{100 * c['found'] / max(1, c['n']):7.1f}%   {c['decodes'] / max(1, c['n']):.0f}")
    c = res["remover"]
    L += ["", f"After TrustMark's own public remover: {c['found']}/{c['n']} still detected", "",
          "False positives (images that were never watermarked):"]
    tot_n = tot_h = 0
    for label, d in res["negatives"].items():
        for name, c in d.items():
            L.append(f"  {label:24s} {name:34s} HobbyLM {c['hobbylm']}/{c['n']}, any TrustMark codeword {c['any_trustmark']}/{c['n']}")
            tot_n += c["n"]; tot_h += c["hobbylm"]
    L.append(f"  total: {tot_h} false positives in {tot_n} checks")
    c = res["deep_negatives"]
    L.append(f"  crop search on {c['n']} never-watermarked images ({c['decodes']} decodes): {c['hobbylm']} false positives")
    L += ["", "Detection by image type (none / JPEG 75 / resize 50% / centre crop 50% / screenshot):"]
    for g, d in res["by_group"].items():
        L.append(f"  {g:28s} " + " / ".join(f"{100 * d[a][1] / d[a][0]:.0f}%" for a in NEG_ATTACKS) + f"   (n={d['none'][0]})")
    txt = "\n".join(L)
    open("eval/watermark/results.txt", "w", encoding="utf-8").write(txt)
    json.dump(res, open("eval/watermark/results.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
