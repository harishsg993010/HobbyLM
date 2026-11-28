"""ComfyUI nodes for HobbyLM-Image v2: text-to-image, instruction editing and text rendering.

The nodes wrap hobby_image/inference.py (the model's own sampler) instead of ComfyUI's KSampler: the model uses a
DC-AE f32 autoencoder, CLIP-L + FLAN-T5 fused conditioning and a two-panel layout for editing and text, none of
which map onto ComfyUI's built-in MODEL / CLIP / VAE types.
"""
import os

import numpy as np
import torch
from PIL import Image

import folder_paths
import comfy.utils

from .hobby_image.glyph import glyph_panel, quoted, default_layout
from .hobby_image import watermark as WM

WATERMARK = ("BOOLEAN", {"default": True, "tooltip": "Embed the invisible HobbyLM-Image watermark (TrustMark) in the output."})

MODEL_DIR = os.path.join(folder_paths.models_dir, "hobbylm")
os.makedirs(MODEL_DIR, exist_ok=True)
_loaded = {}                                                    # path -> HobbyImage, so re-running a graph does not reload


def _ckpts():
    names = [f for f in sorted(os.listdir(MODEL_DIR)) if f.endswith(".pt")]
    return names or ["put model_v2_768u.pt in ComfyUI/models/hobbylm"]


def _to_comfy(pils):
    """PIL list -> ComfyUI IMAGE (B, H, W, 3) float 0..1."""
    return torch.from_numpy(np.stack([np.asarray(p.convert("RGB")) for p in pils]).astype(np.float32) / 255.0)


def _to_pil(images):
    """ComfyUI IMAGE -> PIL list."""
    return [Image.fromarray((im.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)) for im in images]


class HobbyLMLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ckpt_name": (_ckpts(),)}}

    RETURN_TYPES = ("HOBBYLM_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "HobbyLM-Image"
    DESCRIPTION = ("Loads a HobbyLM-Image v2 checkpoint from ComfyUI/models/hobbylm. The text encoders (CLIP-L, "
                   "FLAN-T5-Large) and the DC-AE autoencoder are downloaded from Hugging Face on first use.")

    def load(self, ckpt_name):
        path = os.path.join(MODEL_DIR, ckpt_name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found. Put the .pt checkpoint in ComfyUI/models/hobbylm and refresh.")
        if not torch.cuda.is_available():
            raise RuntimeError("HobbyLM-Image needs a CUDA GPU (the sampler runs in bfloat16 autocast).")
        if path not in _loaded:
            from .hobby_image.inference import HobbyImage
            _loaded.clear()
            _loaded[path] = HobbyImage(path, device="cuda")
        return (_loaded[path],)


class HobbyLMGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("HOBBYLM_MODEL",),
            "prompt": ("STRING", {"multiline": True, "default": "a red fox sitting in a snowy forest, golden hour light, photo"}),
            "resolution": (["768", "512"], {"default": "768"}),
            "steps": ("INT", {"default": 50, "min": 4, "max": 200}),
            "cfg": ("FLOAT", {"default": 4.5, "min": 1.0, "max": 15.0, "step": 0.1}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            "watermark": WATERMARK,
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "HobbyLM-Image"
    DESCRIPTION = "Text-to-image, square, 768px (default) or 512px."

    def run(self, model, prompt, resolution, steps, cfg, seed, batch_size, watermark=True):
        pbar = comfy.utils.ProgressBar(1)
        ims = model.generate([prompt] * batch_size, res=int(resolution), steps=steps, cfg=cfg, seed=seed % (2 ** 63),
                             watermark=watermark)
        pbar.update(1)
        return (_to_comfy(ims),)


class HobbyLMEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("HOBBYLM_MODEL",),
            "image": ("IMAGE",),
            "instruction": ("STRING", {"multiline": True, "default": "make the car blue"}),
            "steps": ("INT", {"default": 50, "min": 4, "max": 200}),
            "text_guidance": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 15.0, "step": 0.1}),
            "image_guidance": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 5.0, "step": 0.05}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "watermark": WATERMARK,
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "HobbyLM-Image"
    DESCRIPTION = ("Instruction editing. The image is edited at 512px (non-square inputs are padded, then cropped "
                   "back) and returned at its input size. Higher text guidance = stronger edit; higher image "
                   "guidance = closer to the source.")

    def run(self, model, image, instruction, steps, text_guidance, image_guidance, seed, watermark=True):
        src = _to_pil(image)
        out = model.edit(src, [instruction] * len(src), steps=steps, cfg_t=text_guidance, cfg_i=image_guidance,
                         seed=seed % (2 ** 63), watermark=watermark)
        return (_to_comfy(out),)


class HobbyLMText:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("HOBBYLM_MODEL",),
            "prompt": ("STRING", {"multiline": True, "default": 'a road sign in the desert that says "NEXT EXIT" under a blue sky'}),
            "layout": (["one word per line", "one phrase per line"], {"default": "one word per line"}),
            "steps": ("INT", {"default": 50, "min": 4, "max": 200}),
            "text_guidance": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 15.0, "step": 0.1}),
            "glyph_guidance": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 5.0, "step": 0.05}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            "watermark": WATERMARK,
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "glyph_panel")
    FUNCTION = "run"
    CATEGORY = "HobbyLM-Image"
    DESCRIPTION = ('Text rendering at 512px. Put the words to draw in "double quotes" in the prompt. They are '
                   "rendered into a glyph panel (second output) that the model copies the spelling from. Works "
                   "best for one to three short words in bold print on flat surfaces.")

    def run(self, model, prompt, layout, steps, text_guidance, glyph_guidance, seed, batch_size, watermark=True):
        phrases = quoted(prompt)
        if not phrases:
            raise ValueError('HobbyLM Text: put the words to render in "double quotes" in the prompt.')
        words = [w for t in phrases for w in t.split()] if layout == "one word per line" else phrases
        items = default_layout(words, 512)
        out = model.text([prompt] * batch_size, layouts=[items] * batch_size, steps=steps, cfg_t=text_guidance,
                         cfg_i=glyph_guidance, seed=seed % (2 ** 63), watermark=watermark)
        return (_to_comfy(out), _to_comfy([glyph_panel(items, 512)]))


class HobbyLMDetectWatermark:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)},
                "optional": {"deep_search": ("BOOLEAN", {"default": False, "tooltip": "Also search for a cropped image. Slow: up to about 130 decodes per image when nothing is found."})}}

    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("is_hobbylm", "report")
    FUNCTION = "run"
    CATEGORY = "HobbyLM-Image"
    OUTPUT_NODE = True
    DESCRIPTION = ("Checks an image for the invisible HobbyLM-Image watermark. Runs on CPU and needs no checkpoint. "
                   "For a batch, is_hobbylm is true only if every image carries the mark.")

    def run(self, image, deep_search=False):
        res = [WM.detect(p, deep=deep_search) for p in _to_pil(image)]
        lines = [(f"image {i}: watermark FOUND (checkpoint tag {r['tag']})" if r["hobbylm"] else
                  f"image {i}: another TrustMark payload ({r['payload']!r}), not HobbyLM-Image" if r["present"] else
                  f"image {i}: watermark not found") for i, r in enumerate(res)]
        report = "\n".join(lines)
        return {"ui": {"text": [report]}, "result": (all(r["hobbylm"] for r in res), report)}


NODE_CLASS_MAPPINGS = {
    "HobbyLMDetectWatermark": HobbyLMDetectWatermark,
    "HobbyLMLoader": HobbyLMLoader,
    "HobbyLMGenerate": HobbyLMGenerate,
    "HobbyLMEdit": HobbyLMEdit,
    "HobbyLMText": HobbyLMText,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "HobbyLMDetectWatermark": "HobbyLM-Image Detect Watermark",
    "HobbyLMLoader": "HobbyLM-Image Loader",
    "HobbyLMGenerate": "HobbyLM-Image Generate",
    "HobbyLMEdit": "HobbyLM-Image Edit",
    "HobbyLMText": "HobbyLM-Image Text",
}
