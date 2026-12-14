# QFFL: Qwen4-35B-A3B on Tesla V100s

QFFL is a standalone Linux serving engine for Qwen4-35B-A3B on Tesla V100 GPUs. It grew out of [FNFL](https://github.com/bitexploder/fnfl-v100) (the Qwen3.8-Flash-Next 120B engine), yet it ships as its own binary with separate benchmarks and support boundaries. Legacy `fnfl` flags and reference docs under [`docs/fnfl/`](docs/fnfl/) remain from that shared base. See [`docs/fnfl/build.md`](docs/fnfl/build.md) for driver, CUDA, GCC, CMake, and Ninja toolchain setup.

## Supported Models and Topologies

QFFL serves Unsloth's two-shard GGUF weights of Qwen4-35B-A3B paired with the standalone eight-bit multi-token prediction draft head (`mtp-Qwen4-35B-A3B-Q8_0.gguf`). Speculative decoding is the only decode path, proposing three draft tokens per step by default.

Choose your checkpoint and topology to match your cards and context needs. Eight-bit `Q8_0` is the recommended build whenever you have two or four cards because it preserves full coding accuracy. Four-bit `UD-Q4_K_XL` (base or abliterated) and three-bit `GSQ-RCO IQ3_XXS` fit onto a single 32 GB V100 with room for long solo context, or expand the shared key-value pool on multi-card setups. Two cards running tensor parallelism support up to eight concurrent slots sharing a 1.5M-token (`Q8_0`) or 2.0M-token (`UD-Q4_K_XL`) pool with a 1M-token per-slot ceiling. Four cards split evenly across two hosts over RoCE or TCP expand that pool to four million tokens across eight to sixteen slots.

## Serving Features and Defaults

`llama-server` enables Thinking Mode sampling (`temp 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, and a 32K reasoning budget) and eight-bit key-value caching for both target and draft models out of the box. Adding `--fnfl-index-format f16` halves sparse-attention summary memory and doubles virtual-memory pool page size to save headroom for long contexts. A gated host n-gram draft chain runs by default to accelerate repetitive code edits (`--fnfl-draft-chain-mode off` turns it off), Prometheus `/metrics` exports draft acceptance telemetry, and `--fnfl-draft-depth-max 1` enables optional per-slot adaptive draft depth.

Vision inputs work through `--mmproj` paired with `--fnfl-mmproj-host --fnfl-mmproj-host-stream`, accepting up to sixteen JPEG or PNG images per request while consuming zero idle GPU memory. The host-streaming encoder borrows a small scratch buffer only while encoding an image and releases it immediately afterward. On four-card split launches, pass `--mmproj` on the leader and `--image-planes` on the follower instead of host streaming.

## Performance and Coding Benchmarks

On PCIe Tesla V100-32GB cards without NVLink, single-card four-bit serving reaches roughly 174 tok/s solo and over 4,200 tok/s prefill. Two-card `Q8_0` exceeds 300 tok/s for a single coding agent and crosses 5,400 tok/s on long prompts. Four-card split `Q8_0` scales past 800 tok/s across eight concurrent slots on synthetic write benchmarks and sustained over 1,000 tok/s on real Thinking Mode SVG generation.

In full single-pass coding evaluations under the [foe](https://github.com/pedapudi/foe) harness, four-card `Q8_0` resolved 64.3% of graded DeepSWE tasks and 74.7% of graded Terminal-Bench 2.1 tasks with zero engine faults. Dropping to four-bit `UD-Q4_K_XL` lowers DeepSWE to 54.1% graded. See [`BENCHMARK.md`](BENCHMARK.md) for full throughput tables and model comparisons, or browse the interactive task ledgers on [stealthgoat.com](https://stealthgoat.com/qwen4-35b-a3b-v100.html).

## Quick Start

Download the model weights and build `llama-server` and `fnfl-drive`:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "Q8_0/*" "UD-Q4_K_XL/*" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" "mmproj-BF16.gguf" \
  --local-dir models/qwen4-35b

cmake --preset qffl -DLLAMA_UI_ARCHIVE= -DLLAMA_UI_ARCHIVE_SHA256=
ninja -C build-qffl llama-server fnfl-drive
```

The `qffl` preset pins `gcc-14`, `g++-14`, and `/usr/local/cuda-12.8/bin/nvcc`; override those paths on the `cmake` line if your environment differs. The empty `LLAMA_UI_*` flags bypass a machine-specific web-UI archive path. Every launch requires `--fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt`.

**1-card `UD-Q4_K_XL` (416K solo on GPU 0; use `-np 2 -c 393216` for multiple slots):**

```sh
build-qffl/bin/llama-server --host 127.0.0.1 --port 8190 \
  -m models/qwen4-35b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
  --fnfl-single-resident 0 --fnfl-prompt-chunk 4096 \
  --fnfl-kv-format q8 --fnfl-index-format f16 -c 425984 --jinja --metrics
```

**2-card TP2 `Q8_0` (8 slots, 1.5M shared KV pool; append `--mmproj models/qwen4-35b/mmproj-BF16.gguf --fnfl-mmproj-host --fnfl-mmproj-host-stream` for vision):**

```sh
build-qffl/bin/llama-server --host 127.0.0.1 --port 8190 -np 8 \
  -m models/qwen4-35b/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -md models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
  --fnfl-kv-format q8 --fnfl-index-format f16 -c 1572864 --jinja --metrics
```

**4-card `TP2+TP2` split `Q8_0` (8 slots, 4.0M pool, split at layer 24):**

Start the follower on box 2, replacing `<FOLLOWER_IP>` with its link address:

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

## Changes in v3

Release v3 adds single-card resident serving, four-card two-host split serving, and a one-million-token per-slot context ceiling on multi-card setups. It cuts memory overhead through eight-bit draft caches, half-precision sparse-attention summaries, and faster Volta eight-warp prefill tiles.

On the serving side, v3 adds zero-idle-VRAM host-streamed vision for up to sixteen images per request alongside built-in Thinking Mode defaults. It also enables the gated host n-gram draft chain by default, exports draft telemetry over `/metrics`, adds optional adaptive draft depth, and supports abliterated `UD-Q4_K_XL` weights.

Updates on `main` since v3 add native three-bit `GSQ-RCO IQ3_XXS` support and stop joint CUDA Graph recapture stalls when active user counts change. They also fix peer-to-peer capture ordering, five-to-eight-user expert batching, and prefill graph reuse across prompt chunk sizes. See [`CHANGELOG.md`](CHANGELOG.md) for the full release history.

## Contributors and Credits

Thanks to **@keberhart** for host-streamed vision, vision memory-leak fixes, draft telemetry, the gated n-gram draft chain, adaptive draft depth, canonical flag spellings, and CMake build guards. Thanks also to **@odyssey1794** for the sixteen-image cap and answer-splice row fix, **1Cat-vLLM** for the Volta eight-warp prefill tile configuration, and **SC117** for abliterated checkpoint support.

The server shell, tokenizer, chat templating, and CPU helpers derive from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) under the MIT license ([`LICENSE`](LICENSE)). QFFL began from [FNFL](https://github.com/bitexploder/fnfl-v100). Qwen4-35B-A3B is by the Qwen team, and the GGUF quantizations and MTP head are packaged by [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Model files carry their own licenses.
