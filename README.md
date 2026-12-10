# QFFL: Qwen4-35B-A3B on two Tesla V100s

**This is not FNFL.** QFFL is a separate, early project. It started from the FNFL engine's code ([bitexploder/fnfl-v100](https://github.com/bitexploder/fnfl-v100), the Qwen3.8-Flash-Next engine) and was retargeted at a different model, Qwen4-35B-A3B. It is built as its own binary for that one model. Nothing here is an FNFL release, and FNFL's numbers, claims and support notes do not carry over to it. The `docs/fnfl/` pages and the `fnfl` names in the code and switches come from that shared starting point. They describe how the engine works in general, but the model details in them are Flash-Next's, not this model's.

This is a preview. Expect sharp edges, missing options and things I didn't think about.

## What it runs

- **Target model:** Qwen4-35B-A3B in one of two Unsloth quantizations, each two GGUF shards. The same binary runs both.
  - `Q8_0` (60 GB) is the one to use. In my informal tests it gives far more consistent answers than Q4 (see [Benchmarks](#benchmarks)).
  - `UD-Q4_K_XL` (36 GB) also runs. It is smaller, and in my one comparison it got more total throughput with four users.
- **Draft model:** Unsloth's standalone MTP head, `mtp-Qwen4-35B-A3B-Q8_0.gguf`. Speculative decoding is the only decode path, so the draft is required. The default is 3 draft proposals a step.
- **Hardware:** two Tesla V100 32 GB cards (`sm_70`) with peer-to-peer access, with no NVLink. It was tested on two machines with two PG500-216 cards each, one on PCIe 3.0 x8 per card and one on x16.
- **Users:** one to four at once (`-np 1` to `-np 4`), sharing one 8-bit KV pool.
- **API:** the standard OpenAI-compatible HTTP endpoint, with tool calls.

The toolchain requirements are the same as FNFL's: NVIDIA driver 580, CUDA 12.x (12.8 tested), GCC/G++ 14, CMake, Ninja and Linux. [`docs/fnfl/build.md`](docs/fnfl/build.md) has the details.

## Quick start

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir models/qwen4-35b

cmake --preset qffl -DLLAMA_UI_ARCHIVE= -DLLAMA_UI_ARCHIVE_SHA256=
ninja -C build-qffl llama-server

build-qffl/bin/llama-server --host 127.0.0.1 --port 8190 -np 4 --jinja \
-m models/qwen4-35b/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
-md models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
--fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
--fnfl-kv-format q8 -c 786432
```

- The `qffl` preset names `gcc-14`, `g++-14` and `/usr/local/cuda-12.8/bin/nvcc`. Override them on the command line if yours live somewhere else. The two empty `LLAMA_UI_*` settings turn off a pinned web-UI archive path from the test machine.
- `--fnfl-draft-subset` names the draft's vocabulary list, which ships in this repository. Always pass it.
- `-c 786432` is the shared KV pool for all four users, and each conversation can still grow to 262,144 tokens. With `UD-Q4_K_XL`, download `UD-Q4_K_XL/*` instead, point `-m` at its first shard, and use `-c 1048576`: the smaller weights leave room for a bigger pool.

## Benchmarks

Proper benchmark data is coming. For now, here are some informal numbers from drawing pelicans.

The test asks the model to "Generate an SVG of a pelican riding a bicycle", 48 times, four requests at a time. Every request uses the server's default sampling (temperature 0.8, top-k 20), starts from an empty context and has no token cap. The servers are the command above with 4 slots.

- **Q8_0** (v2, PCIe x16 machine): 47 of 48 drawings rendered. Each request decoded at about 172 tok/s, and the four together averaged about 520 tok/s. The drawings are remarkably consistent: nearly every one is the same clean pelican on a bicycle. It thinks about 2.5 times as long as Q4 before drawing. [All 48 drawings](https://stealthgoat.com/fnfl/pelicans13.html).
- **UD-Q4_K_XL** (v1, PCIe x8 machine): 47 of 48 drawings rendered. Each request decoded at about 166 tok/s, and the four together averaged about 610 tok/s. One request alone ran at 366 tok/s. The drawings are much more varied and creative, with more that come out wrong. [All 48 drawings](https://stealthgoat.com/fnfl/pelicans12.html).

The two runs differ in build and machine as well as quantization, so treat the speed comparison as rough. The difference in consistency is plain to see on the pages.

## Getting in touch

Start a discussion or open an issue. Pull requests are unlikely to get looked at unless they fit the project's goals.

## Credits and license

The server, tokenizer, chat templating and some CPU code come from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) (MIT; see [`LICENSE`](LICENSE)). The engine began as [FNFL](https://github.com/bitexploder/fnfl-v100). The model is Qwen4-35B-A3B by the Qwen team, and the quantization and MTP head files are from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). The model files carry their own licenses.
