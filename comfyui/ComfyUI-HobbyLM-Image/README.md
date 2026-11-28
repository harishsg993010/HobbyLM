# ComfyUI-HobbyLM-Image

ComfyUI nodes for HobbyLM-Image v2 (`model_v2_768u`): text-to-image, instruction editing and text rendering from one 333M checkpoint.

## Install

1. Copy this folder to `ComfyUI/custom_nodes/ComfyUI-HobbyLM-Image`.
2. Install the requirements into ComfyUI's Python: `pip install -r requirements.txt`.
3. Put `model_v2_768u.pt` in `ComfyUI/models/hobbylm/` (the folder is created the first time ComfyUI starts with the nodes installed).
4. Restart ComfyUI. The nodes appear under **HobbyLM-Image**.

On first use the loader downloads the text encoders (`openai/clip-vit-large-patch14`, `google/flan-t5-large`) and the autoencoder (`mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers`) from Hugging Face, about 3.5 GB in total.

A CUDA GPU is required. The checkpoint is a PyTorch `.pt` file loaded with pickle, so only load one you trust.

## Nodes

| Node | Inputs | Output |
|---|---|---|
| **HobbyLM-Image Loader** | checkpoint name | `HOBBYLM_MODEL` |
| **HobbyLM-Image Generate** | model, prompt, resolution (768 or 512), steps, cfg, seed, batch size | `IMAGE` |
| **HobbyLM-Image Edit** | model, image, instruction, steps, text guidance, image guidance, seed | `IMAGE` at the input size |
| **HobbyLM-Image Text** | model, prompt with the words in `"double quotes"`, layout, steps, guidance, seed, batch size | `IMAGE` (512px) and the glyph panel |

| **HobbyLM-Image Detect Watermark** | image, deep search (off by default) | `BOOLEAN` (is it HobbyLM-Image output) and a text report |

The outputs are standard ComfyUI images, so they connect to Save Image, Preview Image, upscalers and any other image node. The Edit node takes any ComfyUI image, including one from Load Image.

## Watermark

The Generate, Edit and Text nodes embed an invisible watermark in every output by default (the `watermark` toggle turns it off). It is [TrustMark](https://github.com/adobe/trustmark) variant Q with the payload `HLMI` plus a 4-character checkpoint tag. The Detect Watermark node reads it back on CPU and needs no checkpoint; it also works on images loaded with Load Image.

- The mark survives JPEG and WebP compression, resizing, screenshots, blur, noise, flips and 90° rotations.
- A crop that removes more than about a third of the image needs `deep search`, which takes up to about 130 decodes per image. Crops that keep a quarter of the image or less are not recovered, and neither are small-angle rotations.
- It is not tamper-proof: TrustMark publishes a remover, and the toggle is there for anyone to switch off.
- The glyph panel output of the Text node is not watermarked.
- ComfyUI's Save Image writes its own workflow metadata, not the AI-generated label that the command line (`python -m hobby_image.inference`) writes.

`trustmark` downloads its small model files on first use. On Windows, if `pip install trustmark` fails with a `UnicodeDecodeError`, set `PYTHONUTF8=1` and install again.

## Why these are wrapper nodes

The model does not plug into KSampler, CLIP Text Encode or VAE Decode. It uses a DC-AE f32 autoencoder, fused CLIP-L and FLAN-T5 conditioning, and a two-panel layout for editing and text, so the nodes run the model's own Euler sampler.

## Settings that work

- **Generate:** 768px, 50 steps, cfg 4.5.
- **Edit:** text guidance 7.5, image guidance 1.2. Raise text guidance if the edit is too weak; raise image guidance if the result drifts from the source.
- **Text:** one to three short words, bold print on flat surfaces (signs, shirts, mugs, book covers). "One word per line" gives larger letters and spells better.

## Example workflows

`example_workflows/` has three workflows in ComfyUI's API format: text-to-image, generate-then-edit, and text rendering. Drag one onto the ComfyUI canvas to load it, or post it to the `/prompt` endpoint.
