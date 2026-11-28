"""Check whether an image carries the HobbyLM-Image watermark and metadata. Runs on CPU.

    python -m hobby_image.detect image.jpg [more.png ...]
    python -m hobby_image.detect --deep cropped.jpg        # also search for a cropped image (slow)

Exit code 0 if every image carries the watermark, 1 otherwise.
"""
import sys

from PIL import Image

from .watermark import detect, read_metadata


def check(path: str, deep: bool = False) -> dict:
    r = detect(Image.open(path), deep=deep)
    r["metadata"] = read_metadata(path)
    return r


if __name__ == "__main__":
    deep = "--deep" in sys.argv
    paths = [a for a in sys.argv[1:] if a != "--deep"]
    if not paths:
        print(__doc__); sys.exit(2)
    ok = True
    for p in paths:
        r = check(p, deep)
        ok = ok and r["hobbylm"]
        how = (", read at %d degrees" % r["rotation"] if r["rotation"] else "") + (", found by the crop search" if r["crop_search"] else "")
        wm = f"watermark FOUND (checkpoint tag {r['tag']}{how})" if r["hobbylm"] else (
            f"another TrustMark payload found ({r['payload']!r}), not HobbyLM-Image" if r["present"] else "watermark not found")
        md = r["metadata"]
        meta = ("metadata: AI-generated label present" if md["ai_generated_label"] else "metadata: no AI-generated label") + (
            f", record {md['record']}" if md["record"] else "")
        print(f"{p}: {wm}; {meta}")
    sys.exit(0 if ok else 1)
