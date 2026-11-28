---
license: apache-2.0
language:
- en
tags:
- hobbylm
- gguf
- mixture-of-experts
base_model: harims95/hobbylm-1B-instruct
---

<div align="center">
<img src="https://huggingface.co/harims95/hobbylm-1B/resolve/main/assets/fuellabs-banner.jpg" width="100%" alt="Fuel Labs" />
<h1>HobbyLM-1B GGUF</h1>
<p><b>GGUF files of HobbyLM-1B Instruct and the HobbyLM-1B base model. A patched runtime is required.</b><br/>
HobbyLM by <a href="https://fuellabs.in" target="_blank">Fuel Labs</a></p>
<p>
<a href="https://github.com/fuellabs-ai/hobbylm-1b/releases/tag/v1.0.0" target="_blank">Windows App + Patched Runtimes</a> |
<a href="https://huggingface.co/harims95/hobbylm-1B-instruct" target="_blank">Instruct Model</a> |
<a href="https://huggingface.co/harims95/hobbylm-1B-mlx" target="_blank">MLX (Apple)</a> |
<a href="https://huggingface.co/harims95/hobbylm-1B" target="_blank">Base Model</a> |
<a href="https://huggingface.co/spaces/harims95/hobbylm-1b-chat" target="_blank">Online Demo</a> |
<a href="https://github.com/fuellabs-ai/hobbylm-1b" target="_blank">GitHub</a>
</p>
</div>

**Easiest way to try it on Windows:** the double-click chat bundle in the [HobbyLM 1.0.0 release](https://github.com/fuellabs-ai/hobbylm-1b/releases/tag/v1.0.0). Download `HobbyLM-1B-Chat-Windows-x64-1.0.0.zip`, extract it and double-click `Start HobbyLM.bat`; the chat opens in your browser and runs offline. It already contains the Q4_K_M file below and the patched runtime.

> [!IMPORTANT]
> **These files need a patched runtime.**
> - **Tested and fails:** stock Ollama v0.35.1 (`attn_qkv.weight` shape error).
> - **Not run:** unpatched llama.cpp. Its code expects the same tensor shape that Ollama rejects, so it needs our one-line patch.
> - **Not validated:** LM Studio, Docker Model Runner and other GGUF tools.
>
> Use the patched Windows runtimes from the [release page](https://github.com/fuellabs-ai/hobbylm-1b/releases/tag/v1.0.0), or build llama.cpp `63bef272` with [`bailingmoe2_decoupled_head_dim.patch`](https://github.com/fuellabs-ai/hobbylm-1b/tree/main/runtimes/llama.cpp).

**Why do the files say `bailingmoe2`?** `bailingmoe2` is the name of an architecture already built into llama.cpp, added for inclusionAI's Ling 2.0 models (`BailingMoeV2`). HobbyLM is not based on, derived from or affiliated with those models: it was designed and trained from scratch (architecture by Harish; trained by Fuel Labs). The GGUF files reuse this llama.cpp code path only because its layout matches HobbyLM's: a sigmoid-routed mixture of experts with expert-bias selection, a shared expert and a leading dense layer, plus grouped-query attention with QK-norm. The one difference, HobbyLM's 2,048-wide attention against a 1,024 hidden size, is what `bailingmoe2_decoupled_head_dim.patch` fixes.

## Files

| File | Model | Bytes | Context | SHA-256 |
|---|---|---:|---:|---|
| `hobbylm-1b-sft-3450-Q4_K_M.gguf` | **Instruct** | 729,156,672 | 4096 | `0a1d1d4a7e545c51e8fdaa61707b5bf7d09cb4e948fc9b09c3ec2789c493cdbb` |
| `hobbylm-1b-sft-3450-Q8_0.gguf` | **Instruct** | 1,162,260,544 | 4096 | `e221874f367c8749ea10bc88c9d3047a1d5041b920b145505a07a31309967b8b` |
| `hobbylm-1b-sft-3450-F32.gguf` | **Instruct** | 4,356,323,328 | 4096 | `649220cef142151e6b38140a4a77123795732bb57421474019ebe4811264ac33` |
| `hobbylm-1b-base-F32.gguf` | **Base** (final annealed base; text continuation, no chat template) | 4,356,322,592 | 1024 | `ac665852753b1b8568229bc9a646a914f84f1896d0c1067a159d7c3b8ded581c` |

- **Same files as released:** byte-identical to the files first published on 2026-10-07 in the base repository's `gguf/` folder (`harims95/hobbylm-1b-hf`, now [`hobbylm-1B`](https://huggingface.co/harims95/hobbylm-1B), revision `dc11aab4e06fd2000313c8821557a86e8368bf58`), where older pinned download commands still find them. Checksums: `SHA256SUMS.txt`.
- **Conversion:** from the released `model.safetensors` with [`to_gguf_1b.py`](https://github.com/fuellabs-ai/hobbylm-1b/tree/main/gguf), which reproduces the Instruct F32 file bit for bit. Q8_0 and Q4_K_M were made with `llama-quantize` and keep the router and expert-bias tensors in F32.
- **Chat template:** embedded in the instruct files; run llama.cpp with `--jinja`.

**Download one file (pinned revision):**

```bash
huggingface-cli download harims95/hobbylm-1B-gguf hobbylm-1b-sft-3450-Q4_K_M.gguf --revision f8bc034403026b2706f5275702d3801753b87c34 --local-dir .
sha256sum hobbylm-1b-sft-3450-Q4_K_M.gguf   # compare with SHA256SUMS.txt
```

Replace the file name for Q8_0, F32 or the base F32 file.

## Checks against the original model (fp32 Transformers outputs)

| File | 7 fixed prompts, token-identical | Function calls / extraction equal | Perplexity vs F32* |
|---|---:|---|---:|
| Instruct F32 | 6/7 | 3/3 · 2/2 | — |
| Instruct Q8_0 | **7/7** | 3/3 · 2/2 | +0.02% |
| Instruct Q4_K_M | 6/7 | 3/3 · 2/2 | +1.1% |
| Base F32 | one 40-token greedy continuation identical | — | — |

- **Non-identical outputs:** the one non-identical case in each 6/7 row is the same long rewrite prompt, which stays on task.
- \***Perplexity** was measured on the model's own evaluation prompts and outputs, so it shows relative quantisation loss only.
- **No benchmarks were run on the GGUF files.** The release evaluation ran on the fp32 Transformers models; see the [instruct](https://huggingface.co/harims95/hobbylm-1B-instruct) and [base](https://huggingface.co/harims95/hobbylm-1B) model cards. These checks do not establish general quality parity.

## Tested platform

Windows 11 x86-64, **CPU backend**, on **one machine** (AMD Ryzen 9 5900HX, AVX2 "haswell" code path). Not tested: other x86-64 CPU variants included in the runtimes, Windows on ARM, Linux, macOS and any GPU backend.

## Run with the patched llama.cpp

Unzip `hobbylm-llama.cpp-63bef27-patched-windows-x64-cpu-1.0.0.zip` from the [release page](https://github.com/fuellabs-ai/hobbylm-1b/releases/tag/v1.0.0). In that folder, run:

```
start-chat-server.bat "C:\path\to\hobbylm-1b-sft-3450-Q4_K_M.gguf"
```

Then open the address it prints (`http://127.0.0.1:8080/`, this computer only). For the base model:

```
run-base-completion.bat "C:\path\to\hobbylm-1b-base-F32.gguf" "text to continue"
```

## Run with the patched Ollama

Unzip `hobbylm-ollama-0.35.1-patched-windows-x64-cpu-1.0.0.zip` from the release page and follow its README. It runs separately from any installed Ollama (port 127.0.0.1:11435, its own data folder). The included `Modelfile.hobbylm-1b-sft-q4` sets the chat template, the `<|endoftext|>` stop token and greedy decoding.

All runtime packages are **unofficial** builds for Windows x86-64 CPU, not produced, reviewed or endorsed by the llama.cpp/ggml or Ollama projects; the rebuilt binaries are not code-signed. Patches and build steps: [`runtimes/`](https://github.com/fuellabs-ai/hobbylm-1b/tree/main/runtimes) on GitHub.

## License

**Apache License 2.0** (`LICENSE`): the model weights in these files and the HobbyLM architecture code they derive from (by Harish, released with its author's permission). Not covered: third-party training data (its terms and the open training-data question are in `NOTICE` and the [base model card](https://huggingface.co/harims95/hobbylm-1B#training-data-licence-notes)) and third-party runtime software (its own licences). Tokenizer: GPT-2 BPE (MIT, OpenAI).

## Credits

Built by **Hariharan** and **Prabhurajhan** at [Fuel Labs](https://fuellabs.in). Architecture based on [HobbyLM](https://github.com/harishsg993010/HobbyLM) by **Harish**.
