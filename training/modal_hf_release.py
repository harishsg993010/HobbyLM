"""Release a HobbyLM-Image v2 checkpoint from the Modal volume to Hugging Face.

  modal run training/modal_hf_release.py --action info                       # token owner, write access, image repos
  modal run training/modal_hf_release.py --action upload --repo <user>/<name> --ckpt model_v2_768u
      # uploads /cache/<ckpt>.pt as <ckpt>.pt plus everything in the local folder --assets (README.md, images)
"""
import modal

app = modal.App("hobbylm-hf-release")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
HF = modal.Secret.from_name("huggingface")
img = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub")


def _token():
    import os
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


@app.function(image=img, secrets=[HF], volumes={"/cache": vol}, timeout=10 * 60)
def info(ckpt: str = "model_v2_768u"):
    import os
    from huggingface_hub import HfApi
    api = HfApi(token=_token())
    w = api.whoami()
    name = w["name"]
    role = (w.get("auth") or {}).get("accessToken", {}).get("role")
    repos = [(m.id, m.private, [s.rfilename for s in (api.model_info(m.id).siblings or [])][:40])
             for m in api.list_models(author=name, limit=200) if "image" in m.id.lower()]
    size = os.path.getsize(f"/cache/{ckpt}.pt") if os.path.exists(f"/cache/{ckpt}.pt") else None
    return {"user": name, "token_role": role, "image_repos": repos, "ckpt_bytes": size}


@app.function(image=img, secrets=[HF], volumes={"/cache": vol}, timeout=60 * 60)
def upload(repo: str, ckpt: str, files: dict, message: str):
    """files: {path_in_repo: bytes} for the small assets; the checkpoint goes up straight from the volume."""
    import io
    from huggingface_hub import HfApi, CommitOperationAdd
    api = HfApi(token=_token())
    api.create_repo(repo, repo_type="model", exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f"{ckpt}.pt", path_or_fileobj=f"/cache/{ckpt}.pt")] if ckpt != "none" else []
    ops += [CommitOperationAdd(path_in_repo=k, path_or_fileobj=io.BytesIO(v)) for k, v in files.items()]
    c = api.create_commit(repo, ops, commit_message=message, repo_type="model")
    return {"commit": c.commit_url, "files": [o.path_in_repo for o in ops]}


@app.local_entrypoint()
def main(action: str = "info", repo: str = "", ckpt: str = "model_v2_768u", assets: str = "", message: str = ""):
    import os
    if action == "info":
        print(info.remote(ckpt))
        return
    assert repo, "--repo <user>/<name> is required"
    files = {}
    if assets:
        for root, _, names in os.walk(assets):
            for n in names:
                p = os.path.join(root, n)
                files[os.path.relpath(p, assets).replace(os.sep, "/")] = open(p, "rb").read()
    print("assets:", sorted(files))
    print(upload.remote(repo, ckpt, files, message or f"Add {ckpt} and capability samples"))


@app.function(image=img, secrets=[HF], timeout=15 * 60)
def space_up(repo: str, files: dict, message: str, hardware: str = ""):
    """Create/update a Gradio Space from {path_in_repo: bytes}; sets the HF_TOKEN secret so the app
    can download the private checkpoint. hardware e.g. 'zero-a10g' (needs PRO; failure is reported)."""
    import io
    from huggingface_hub import HfApi, CommitOperationAdd
    api = HfApi(token=_token())
    api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.add_space_secret(repo, "HF_TOKEN", _token())
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=io.BytesIO(v)) for k, v in files.items()]
    c = api.create_commit(repo, ops, commit_message=message, repo_type="space")
    out = {"commit": c.commit_url, "files": [o.path_in_repo for o in ops]}
    if hardware:
        try:
            api.request_space_hardware(repo, hardware)
            out["hardware"] = hardware
        except Exception as e:
            out["hardware_error"] = f"{type(e).__name__}: {e}"
    return out


@app.local_entrypoint()
def space(repo: str, assets: str, message: str = "Update Space", hardware: str = ""):
    import os
    files = {}
    for root, _, names in os.walk(assets):
        if "__pycache__" in root:
            continue
        for n in names:
            if n.endswith((".pyc", ".pyo")):
                continue
            p = os.path.join(root, n)
            files[os.path.relpath(p, assets).replace(os.sep, "/")] = open(p, "rb").read()
    print("files:", sorted(files))
    print(space_up.remote(repo, files, message, hardware))


@app.function(image=img, secrets=[HF], timeout=10 * 60)
def read(repo: str, path: str = "README.md"):
    from huggingface_hub import hf_hub_download
    return open(hf_hub_download(repo, path, token=_token()), encoding="utf-8").read()


@app.local_entrypoint()
def show(repo: str, path: str = "README.md", out: str = ""):
    t = read.remote(repo, path)
    if out:
        open(out, "w", encoding="utf-8").write(t)
    print(t)


img_gpu = (modal.Image.debian_slim(python_version="3.11")
           .pip_install("torch", "numpy", "diffusers>=0.32.0", "transformers", "pillow", "accelerate", "sentencepiece", "protobuf")
           .add_local_dir("hobby_image", "/root/rel/hobby_image", ignore=["__pycache__", "*.pyc"]))


@app.function(image=img_gpu, gpu="L40S", volumes={"/cache": vol}, timeout=20 * 60)
def check(ckpt: str = "model_v2_768u"):
    """Runs the released inference script end to end (generate, edit, text) and returns one strip image."""
    import io, sys
    sys.path.insert(0, "/root/rel")
    from PIL import Image
    from hobby_image.inference import HobbyImage
    m = HobbyImage(f"/cache/{ckpt}.pt")
    a = m.generate(["a yellow vintage car parked in front of a pastel blue house"], res=768)[0]
    wide = a.crop((0, 128, 768, 640))                           # a non-square source for the edit path
    b = m.edit([wide], ["make the car red"])[0]
    c = m.text(['a road sign in the desert that says "NEXT EXIT" under a blue sky'])[0]
    assert b.size == wide.size
    g = Image.new("RGB", (512 * 4 + 24, 512), "white")
    for k, im in enumerate([a.resize((512, 512)), wide.resize((512, 341)), b.resize((512, 341)), c]):
        g.paste(im, (k * 520, 0))
    buf = io.BytesIO(); g.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@app.local_entrypoint()
def checkrun(ckpt: str = "model_v2_768u", out: str = "eval/demo/inference_check.jpg"):
    open(out, "wb").write(check.remote(ckpt))
    print("wrote", out)
