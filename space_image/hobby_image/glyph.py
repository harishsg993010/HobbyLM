"""Glyph panel for text rendering (task id 2): the words to draw, rendered in a plain font on a white square at
the place they should appear. The DiT sees this panel next to the noisy target, the same two-panel layout as
instruction editing, and learns to copy the spelling into the scene."""
import re


def glyph_panel(items, res: int = 512):
    """items: [(text, (x0, y0, x1, y1)), ...] in pixel coordinates of a res x res image -> PIL image."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (res, res), "white")
    d = ImageDraw.Draw(im)
    for text, (x0, y0, x1, y1) in items:
        bw, bh = max(8, x1 - x0), max(8, y1 - y0)
        s = max(8, int(bh * 0.95))
        f = ImageFont.load_default(size=s)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        if r - l > bw:                                          # too wide for the box: shrink to fit
            s = max(8, int(s * bw / (r - l)))
            f = ImageFont.load_default(size=s)
            l, t, r, b = d.textbbox((0, 0), text, font=f)
        d.text((x0 + (bw - (r - l)) / 2 - l, y0 + (bh - (b - t)) / 2 - t), text, font=f, fill="black")
    return im


def quoted(prompt: str):
    """Strings inside double (or curly) quotes in a prompt, in order."""
    return [m.strip() for m in re.findall(r'["“]([^"”]{1,40})["”]', prompt) if m.strip()]


def default_layout(texts, res: int = 512):
    """Boxes for prompts that give no layout: lines stacked around the image centre, each as wide as its
    letters allow at a height of about 1/6 of the image."""
    n = len(texts)
    h = min(res // 6, int(res * 0.6 / max(1, n)))
    y = (res - n * h - (n - 1) * h // 4) // 2
    out = []
    for t in texts:
        w = min(int(res * 0.84), int(h * 0.62 * max(2, len(t))))
        out.append((t, ((res - w) // 2, y, (res + w) // 2, y + h)))
        y += h + h // 4
    return out
