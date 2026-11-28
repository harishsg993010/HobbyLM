"""Runs the ComfyUI node pack (comfyui/ComfyUI-HobbyLM-Image) inside a real ComfyUI on Modal: starts the server,
checks that the nodes registered, queues the three example workflows through /prompt and returns the images.

  modal run training/modal_comfy_test.py
"""
import modal

app = modal.App("hobbylm-comfy-test")
vol = modal.Volume.from_name("dreamlite-cache", create_if_missing=False)
PACK = "/root/ComfyUI/custom_nodes/ComfyUI-HobbyLM-Image"
img = (modal.Image.debian_slim(python_version="3.11")
       .apt_install("git")
       .run_commands("git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /root/ComfyUI",
                     "pip install -r /root/ComfyUI/requirements.txt")
       .pip_install("diffusers>=0.32.0", "transformers", "sentencepiece", "protobuf", "accelerate", "trustmark")
       .add_local_dir("comfyui/ComfyUI-HobbyLM-Image", PACK, ignore=["__pycache__", "*.pyc"]))


@app.function(image=img, gpu="L40S", volumes={"/cache": vol}, timeout=30 * 60)
def run(ckpt: str = "model_v2_768u"):
    import os, json, time, glob, subprocess, urllib.request
    os.makedirs("/root/ComfyUI/models/hobbylm", exist_ok=True)
    os.symlink(f"/cache/{ckpt}.pt", f"/root/ComfyUI/models/hobbylm/{ckpt}.pt")
    log = open("/tmp/comfy.log", "w")
    proc = subprocess.Popen(["python", "main.py", "--listen", "127.0.0.1", "--port", "8188"], cwd="/root/ComfyUI",
                            stdout=log, stderr=subprocess.STDOUT)

    def get(path):
        return json.load(urllib.request.urlopen("http://127.0.0.1:8188" + path, timeout=30))

    rep = {"steps": []}
    for _ in range(120):                                        # wait for the server
        try:
            get("/system_stats"); break
        except Exception:
            time.sleep(2)
    else:
        return {"error": "server did not start", "log": open("/tmp/comfy.log").read()[-6000:]}
    info = get("/object_info")
    ours = sorted(k for k in info if k.startswith("HobbyLM"))
    rep["registered"] = ours
    rep["display"] = {k: info[k]["display_name"] for k in ours}
    rep["loader_choices"] = info["HobbyLMLoader"]["input"]["required"]["ckpt_name"][0] if "HobbyLMLoader" in info else None
    rep["version"] = get("/system_stats").get("system", {}).get("comfyui_version")
    out = {}
    for wf in sorted(glob.glob(PACK + "/example_workflows/*.json")):
        name = os.path.basename(wf)
        body = json.dumps({"prompt": json.load(open(wf))}).encode()
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                "http://127.0.0.1:8188/prompt", data=body, headers={"Content-Type": "application/json"}), timeout=60))
        except urllib.error.HTTPError as e:
            rep["steps"].append({"workflow": name, "queued": False, "error": e.read().decode()[:1500]}); continue
        pid, hist = r["prompt_id"], None
        for _ in range(600):
            h = get(f"/history/{pid}")
            if pid in h:
                hist = h[pid]; break
            time.sleep(2)
        st = (hist or {}).get("status", {})
        files = [im["filename"] for o in (hist or {}).get("outputs", {}).values() for im in o.get("images", [])]
        rep["steps"].append({"workflow": name, "queued": True, "status": st.get("status_str"), "completed": st.get("completed"),
                             "sec": round(time.time() - t0), "files": files,
                             "detect_node": [t for o in (hist or {}).get("outputs", {}).values() for t in o.get("text", [])],
                             "messages": [m for m in st.get("messages", []) if m[0] in ("execution_error",)][:1]})
        for f in files:
            out[f] = open(f"/root/ComfyUI/output/{f}", "rb").read()
    proc.terminate()
    log.close()
    txt = open("/tmp/comfy.log").read()
    rep["log_import"] = [l for l in txt.splitlines() if "HobbyLM" in l or "IMPORT FAILED" in l or "Traceback" in l][:20]
    rep["log_tail"] = txt[-2500:]
    return {"report": rep, "images": out}


@app.local_entrypoint()
def main(ckpt: str = "model_v2_768u"):
    import os, json
    r = run.remote(ckpt)
    os.makedirs("eval/comfy", exist_ok=True)
    for k, v in r.get("images", {}).items():
        open(f"eval/comfy/{k}", "wb").write(v)
    rep = r.get("report", r)
    tail = rep.pop("log_tail", "")
    print(json.dumps(rep, indent=1))
    if any(not s.get("completed") for s in rep.get("steps", [{}])) or not rep.get("steps"):
        print("---- server log tail ----\n" + tail)
    print("images:", sorted(r.get("images", {})))
    import sys
    from PIL import Image
    sys.path.insert(0, ".")
    from hobby_image.watermark import detect                    # the saved files, checked on this machine
    for k in sorted(r.get("images", {})):
        d = detect(Image.open(f"eval/comfy/{k}"))
        print(f"local watermark check {k}: {'FOUND tag ' + d['tag'] if d['hobbylm'] else 'not found'}")
