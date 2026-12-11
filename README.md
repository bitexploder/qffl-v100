# QFFL: Qwen4-35B-A3B on Tesla V100s

**This is not FNFL.** QFFL is a separate project. It started from the FNFL engine ([bitexploder/fnfl-v100](https://github.com/bitexploder/fnfl-v100), the Qwen3.8-Flash-Next 120B engine) and targets Qwen4-35B-A3B as its own binary. Nothing here is an FNFL release, and FNFL's numbers, claims, and support notes do not carry over. The `docs/fnfl/` pages and `fnfl` flags remain from that shared base.

This engine runs on Linux with NVIDIA driver 580, CUDA 12.8 (CUDA 12.x), GCC/G++ 14, CMake, and Ninja. See [`docs/fnfl/build.md`](docs/fnfl/build.md) for toolchain setup.

## What It Runs

QFFL serves Unsloth's two-shard GGUF builds of Qwen4-35B-A3B alongside the standalone MTP draft head (`mtp-Qwen4-35B-A3B-Q8_0.gguf`). Speculative decoding is the only decode path, with 3 MTP draft proposals per step by default. `Q8_0` (60 GB) is recommended on 2-card and 4-card setups; `UD-Q4_K_XL` (36 GB, base or `SC117` abliterated) fits on a single V100 or expands context pools on 2–4 cards.

| Topology | Quant | Max Slots | Context / KV Pool | Key Flags & Notes |
| :--- | :--- | :---: | :--- | :--- |
| **1× V100-32GB** | `UD-Q4_K_XL` (base or `SC117`) | 1 / 2–4 | **416K solo** (`-c 425984`) or **320K–384K** shared pool | `--fnfl-single-resident 0 --fnfl-prompt-chunk 4096` |
| **2× V100-32GB TP2** | `Q8_0` (recommended) | 8 | **1.5M pool** (`-c 1572864`), up to **1M per slot** | `QSA-1M-SELECT` lifts single-slot ceiling to 1M |
| **2× V100-32GB TP2** | `UD-Q4_K_XL` | 8 | **2.0M pool** (`-c 2097152`), up to **1M per slot** | Smaller weights leave room for larger pool |
| **4× V100-32GB (`TP2+TP2`)** | `Q8_0` | 8–16 | **4.0M pool** (`-c 4194304`) | `--fnfl-split-layer 24`, RoCE or TCP; **4.3–9.4 GiB/card** free |
| **4× V100-32GB (`TP2+TP2`)** | `UD-Q4_K_XL` | 8–16 | **4.0M pool** (`-c 4194304`) | Same split pipeline across two machines |

### Vision, Sampling, and Speculative Controls

- **Vision (`--mmproj` + `--fnfl-mmproj-host --fnfl-mmproj-host-stream`):** Accepts JPEG and PNG inputs up to 16 images per request at **0 MiB idle GPU VRAM**. The host-streaming path borrows ~306 MiB of GPU scratch transiently while encoding an image and frees it immediately after. On 4-card split launches, pass `--mmproj` on the leader and `--image-planes` on the `fnfl-drive stage` follower instead of `--fnfl-mmproj-host`.
- **Built-in Thinking Mode & KV defaults:** `llama-server` defaults to Thinking Mode sampling (`temp 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, `--reasoning-budget 32768`) and 8-bit KV for both target and draft (`--fnfl-kv-format q8`, `--fnfl-draft-kv-format auto` resolving to `q8`). Passing `--fnfl-index-format f16` cuts QSA summary VRAM in half and switches VMM KV pool pages from 16K to 32K cells.
- **Draft chain, telemetry, and adaptive depth:** A gated host n-gram draft chain (`s8`) is on by default (`--fnfl-draft-chain-mode off` disables it). Prometheus `/metrics` exports draft acceptance and chain hit telemetry (`s6`), and `--fnfl-draft-depth-max 1` enables opt-in per-slot adaptive draft depth (`s7`).

## Quick Start

Download the weights and build `llama-server` and `fnfl-drive`:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "Q8_0/*" "UD-Q4_K_XL/*" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" "mmproj-BF16.gguf" \
  --local-dir models/qwen4-35b

cmake --preset qffl -DLLAMA_UI_ARCHIVE= -DLLAMA_UI_ARCHIVE_SHA256=
ninja -C build-qffl llama-server fnfl-drive
```

The `qffl` preset pins `gcc-14`, `g++-14`, and `/usr/local/cuda-12.8/bin/nvcc`. Override them on the `cmake` line if your paths differ. The empty `LLAMA_UI_*` flags disable a machine-specific web-UI archive path. Always pass `--fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt`.

**1-card `UD-Q4_K_XL` (416K solo on GPU 0; use `-np 2 -c 393216` for concurrent slots):**

```sh
build-qffl/bin/llama-server --host 127.0.0.1 --port 8190 \
  -m models/qwen4-35b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
  --fnfl-single-resident 0 --fnfl-prompt-chunk 4096 \
  --fnfl-kv-format q8 --fnfl-index-format f16 -c 425984 --jinja --metrics
```

**2-card TP2 `Q8_0` (8 slots, 1.5M shared KV pool; add `--mmproj models/qwen4-35b/mmproj-BF16.gguf --fnfl-mmproj-host --fnfl-mmproj-host-stream` for vision):**

```sh
build-qffl/bin/llama-server --host 127.0.0.1 --port 8190 -np 8 \
  -m models/qwen4-35b/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -md models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
  --fnfl-kv-format q8 --fnfl-index-format f16 -c 1572864 --jinja --metrics
```

**4-card `TP2+TP2` split `Q8_0` (8 slots, 4.0M pool, `--fnfl-split-layer 24`):**

Start the follower on box 2 (replace `<FOLLOWER_IP>` with box 2's IP address on the link):

```sh
build-qffl/bin/fnfl-drive stage \
  --model models/qwen4-35b/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --split-layer 24 --split-addr <FOLLOWER_IP> --split-port 13371 \
  --kv-format q8 --index-format f16 --slots 8 --cells 262144 --pool-cells 4194304 \
  --spec-d 3 --draft-attention dense \
  --draft-subset models/draft-vocab-qwen3.8-flash-next.txt
```

Then start the leader on box 1:

```sh
build-qffl/bin/llama-server --host 127.0.0.1 --port 8190 -np 8 \
  -m models/qwen4-35b/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -md models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
  --fnfl-kv-format q8 --fnfl-index-format f16 -c 4194304 \
  --fnfl-split-layer 24 --fnfl-split-addr <FOLLOWER_IP> --fnfl-split-port 13371 \
  --jinja --metrics
```

## Benchmarks

All numbers below are measured on Tesla V100-32GB (`sm_70`) PCIe machines without NVLink. The 4-card split runs connect two 2-card machines over RoCE (`TP2+TP2`, 8 slots, 4.0M pool).

### 1-Card and 2-Card Single-Box Runs

| Topology & Quant | Workload | Measured Throughput |
| :--- | :--- | :--- |
| **1× V100 `UD-Q4_K_XL`** | Solo decode | ~174 tok/s |
| **1× V100 `UD-Q4_K_XL`** | Prefill at 75K prompt depth | **4,225 tok/s** |
| **1× V100 `UD-Q4_K_XL`** | Verbatim code edits (default n-gram draft chain) | 237 tok/s |
| **2× V100 TP2 `Q8_0`** | Live coding-agent decode | **313–362 tok/s** |
| **2× V100 TP2 `Q8_0`** | Solo 64K prefill | **5,488 tok/s** |
| **2× V100 TP2 `Q8_0`** | `8 × 128K` prefill (headline / cold) | **6,060 tok/s** headline (`5,302 tok/s` cold) |

### 4-Card `TP2+TP2` `Q8_0` (RoCE, 8 Slots, 4.0M Pool)

On vLLM serving benchmarks, 4-card `Q8_0` scales aggregate output from **334 tok/s** (1 user) to **831 tok/s** (8 users) on write-heavy traffic. On Thinking Mode SVG generation, all **32/32** pelicans rendered cleanly at **1,031 tok/s** sustained aggregate across 8 slots.

| Benchmark | Condition / Concurrency | Measured Result |
| :--- | :--- | :--- |
| **vLLM bench (`write`, 128 in / 2,048 out)** | 1 / 4 / 8 users | **334 tok/s** (1u) · **670 tok/s** (4u) · **831 tok/s** (8u, 104/user) |
| **vLLM bench (`long`, 2,048 in / 2,048 out)** | 4 / 8 users | **491 tok/s** (4u) · **629 tok/s** (8u) |
| **32 pelicans across 8 slots (Thinking Mode)** | Real SVG output, 8 active slots | **32/32 valid SVGs**, 262,982 tokens in 255 s — **1,031 tok/s** sustained (~1,123 tok/s peak, 130–158 tok/s/user) |
| **True cold `8 × 128K` pure-read prefill** | 1,024,000 cold tokens, 0 cache/warmup | **7,172 tok/s** aggregate (142.8 s wall, 897 tok/s/user) |
| **DeepSWE (`sql-formatter`, live `foe` 2–3 step loop)** | Full coding agent run | **100% resolved** (`26/26` target tests, `5,709/5,709` existing tests) in **14.6 min** |
| **DeepSWE (`kombu`, live `foe` 2–3 step loop)** | Full coding agent run, 286 turns | **84/85** target tests, `1,421/1,421` existing tests in **10.2 min**, median **308 tok/s** decode (98% prefix cache hits) |

## Changes in v3

- **Topologies & 1M context:** Added 1-card resident serving (`--fnfl-single-resident 0`), 4-card two-machine `TP2+TP2` split (`--fnfl-split-layer 24`), and `QSA-1M-SELECT` for up to **1M context per slot** on 2-card and 4-card setups.
- **KV diet & faster prefill:** Switched default draft KV to `q8`, added `--fnfl-index-format f16` for 32K VMM pool pages and half summary VRAM, and adopted Volta 8-warp SM70 prefill tiles.
- **Vision & prompt handling:** Added host-streamed vision (`--fnfl-mmproj-host --fnfl-mmproj-host-stream`) at 0 MiB idle VRAM, raised the per-request limit to 16 images, and fixed vision memory leaks and answer-splice row handling.
- **Speculative decoding & server defaults:** Built in Thinking Mode sampling defaults, enabled the gated host n-gram draft chain (`s8`) by default, added `/metrics` draft telemetry (`s6`), added opt-in adaptive draft depth (`s7`), and added `SC117` abliterated `UD-Q4_K_XL` weight support.

## Contributors and Credits

- **@keberhart:** Host-streamed vision, vision memory leak fixes, `/metrics` draft telemetry, gated n-gram draft chain, adaptive draft depth, canonical flag spellings, and CMake build guards.
- **@odyssey1794:** 16-image per-request cap and answer-splice row fix.
- **1Cat-vLLM:** Volta 8-warp SM70 prefill tile configuration.
- **SC117:** Abliterated `UD-Q4_K_XL` checkpoint compatibility.

The server, tokenizer, chat templating, and CPU helpers come from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) (MIT; see [`LICENSE`](LICENSE)). The engine began as [FNFL](https://github.com/bitexploder/fnfl-v100). Qwen4-35B-A3B is by the Qwen team, and the GGUF quantizations and MTP head are from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Model files carry their own licenses.
