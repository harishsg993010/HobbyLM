"""Provenance marks for HobbyLM-Image outputs: an invisible watermark in the pixels and a metadata tag in the file.

Invisible watermark: TrustMark (Adobe, MIT licence, arXiv 2311.18297), variant Q, BCH_5 error correction. The
payload is 8 ASCII characters: the prefix "HLMI" plus a 4-character tag for the checkpoint (default "768u").
An image counts as HobbyLM-Image output only if the decoder reports a valid codeword AND the payload starts
with "HLMI", so a stray valid codeword in an unrelated image does not count.

Metadata: an IPTC digital-source-type of "trainedAlgorithmicMedia" (the label platforms read for AI-generated
images) in an XMP packet, plus a JSON record of model, task, prompt and seed. Metadata is lost when a file is
re-encoded or screenshotted; the pixel watermark is the part meant to survive that.

Neither mark is tamper-proof. TrustMark ships its own remover, and anyone running the open weights can turn the
watermark off. The marks identify output from people who leave the defaults on.

    from hobby_image.watermark import embed, detect, save
    im = embed(im)                      # PIL in, PIL out
    detect(im)                          # {'hobbylm': True, 'tag': '768u', 'payload': 'HLMI768u', 'present': True, ...}
    detect(im, deep=True)               # also searches for a cropped image; slow (up to ~130 decodes)

Detection tries the image at 0, 90, 180 and 270 degrees. The watermark does not survive a crop that removes more
than about a third of the area on its own; deep=True puts the image back on larger blank canvases (the decoder
needs the mark at roughly its original position and scale) and recovers most crops that keep 40% or more of the
area. Crops keeping a quarter of the area or less, and small-angle rotations, are not recovered.
    save(im, "out.png", task="generate", prompt="...", seed=0)
"""
import json

PREFIX = "HLMI"
DEFAULT_TAG = "768u"
SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
_tm = None


def _trustmark():
    global _tm
    if _tm is None:
        from trustmark import TrustMark
        _tm = TrustMark(verbose=False, model_type="Q", encoding_type=1, loadRemover=False)   # encoding 1 = BCH_5
    return _tm


def embed(im, tag: str = DEFAULT_TAG, strength: float = 1.0):
    """Returns a copy of the PIL image carrying the invisible watermark PREFIX + tag (tag: up to 4 ASCII characters)."""
    tag = (tag or DEFAULT_TAG)[:4].ljust(4, "_")
    return _trustmark().encode(im.convert("RGB"), PREFIX + tag, MODE="text", WM_STRENGTH=strength)


_SCALES = (1.0, 1.15, 1.32, 1.5)                               # canvas size / crop size, per axis, crop centred
_ANCHORS = tuple((a, b) for a in (0.0, 0.5, 1.0) for b in (0.0, 0.5, 1.0) if (a, b) != (0.5, 0.5))
_ANCHOR_SCALES = (1.0, 1.2, 1.41)


def _canvas(im, sx, sy, ax=0.5, ay=0.5):
    """The image on a canvas sx, sy times its size, filled with its mean colour; ax, ay in 0..1 place it."""
    from PIL import Image
    w, h = round(im.width * sx), round(im.height * sy)
    c = Image.new("RGB", (w, h), tuple(int(v) for v in im.resize((1, 1), Image.BOX).getpixel((0, 0))))
    c.paste(im, (round((w - im.width) * ax), round((h - im.height) * ay)))
    return c


def _candidates(im, deep):
    from PIL import Image
    rots = [(0, im)] + [(d, im.transpose(t)) for d, t in ((90, Image.ROTATE_90), (180, Image.ROTATE_180),
                                                           (270, Image.ROTATE_270))]
    for d, r in rots:                                           # the image as it is, at the four right angles
        yield d, False, r
    if not deep:
        return
    for d, r in rots:                                           # a centred crop
        for sx in _SCALES:
            for sy in _SCALES:
                if (sx, sy) != (1.0, 1.0):
                    yield d, True, _canvas(r, sx, sy)
    for ax, ay in _ANCHORS:                                     # a crop taken from a corner or an edge
        for sx in _ANCHOR_SCALES:
            for sy in _ANCHOR_SCALES:
                if (sx, sy) != (1.0, 1.0):
                    yield 0, True, _canvas(im, sx, sy, ax, ay)


def detect(im, deep: bool = False):
    """{'hobbylm', 'tag', 'payload', 'present', 'rotation', 'crop_search', 'decodes'}. `present` is TrustMark's
    own verdict on the image as given (a valid codeword of any origin); `hobbylm` also requires our prefix.
    `rotation` is the angle at which the mark was read and `crop_search` says whether the crop search found it.
    deep=True adds the crop search (slow: up to about 130 decodes when nothing is found)."""
    im = im.convert("RGB")
    tm, first, n = _trustmark(), None, 0
    for rot, searched, cand in _candidates(im, deep):
        secret, present, _schema = tm.decode(cand, MODE="text")
        n += 1
        present = bool(present) and isinstance(secret, str)
        if first is None:
            first = (secret if present else "", present)
        if present and secret.startswith(PREFIX):
            return {"hobbylm": True, "tag": secret[len(PREFIX):len(PREFIX) + 4].rstrip("_"), "payload": secret,
                    "present": True, "rotation": rot, "crop_search": searched, "decodes": n}
    return {"hobbylm": False, "tag": None, "payload": first[0], "present": first[1], "rotation": None,
            "crop_search": False, "decodes": n}


def _xmp(record: dict) -> bytes:
    desc = json.dumps(record, ensure_ascii=True).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" '
        f'Iptc4xmpExt:DigitalSourceType="{SOURCE_TYPE}" xmp:CreatorTool="HobbyLM-Image v2">'
        f'<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{desc}</rdf:li></rdf:Alt></dc:description>'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def save(im, path: str, model: str = "model_v2_" + DEFAULT_TAG, task: str = "", prompt: str = "", seed=None,
         watermarked: bool = True, quality: int = 95):
    """Saves a PNG, JPEG or WebP with the AI-generated label and a JSON record in the file's metadata."""
    record = {"generator": "HobbyLM-Image v2", "model": model, "task": task, "prompt": prompt, "seed": seed,
              "ai_generated": True, "invisible_watermark": "TrustMark-Q " + PREFIX if watermarked else None}
    xmp = _xmp(record)
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "png":
        from PIL import PngImagePlugin
        info = PngImagePlugin.PngInfo()
        info.add_text("Software", "HobbyLM-Image v2")
        info.add_text("hobbylm", json.dumps(record))
        info.add_itxt("XML:com.adobe.xmp", xmp.decode("utf-8"))
        im.save(path, pnginfo=info)
    elif ext in ("jpg", "jpeg"):
        im.convert("RGB").save(path, quality=quality, xmp=xmp)
    elif ext == "webp":
        im.save(path, quality=quality, xmp=xmp)
    else:
        im.save(path)
    return record


def read_metadata(path: str):
    """The record written by save(), or None. Also reports whether the AI-generated label is present."""
    from PIL import Image
    im = Image.open(path)
    raw = im.info.get("hobbylm")
    xmp = im.info.get("XML:com.adobe.xmp") or im.info.get("xmp") or b""
    if isinstance(xmp, bytes):
        xmp = xmp.decode("utf-8", "ignore")
    rec = None
    if raw:
        rec = json.loads(raw)
    elif "<rdf:li" in xmp:
        try:
            body = xmp.split("<rdf:li", 1)[1].split(">", 1)[1].split("</rdf:li>", 1)[0]
            rec = json.loads(body.replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
        except Exception:
            rec = None
    return {"record": rec, "ai_generated_label": SOURCE_TYPE in xmp}
