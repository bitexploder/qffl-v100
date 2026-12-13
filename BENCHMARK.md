# QFFL Benchmarks: Engine Throughput and Coding Evaluations

This page pairs Tesla V100 inference throughput for `qffl-v100` with full autonomous coding evaluations of Qwen4-35B-A3B on DeepSWE and Terminal-Bench 2.1. An interactive edition with filterable per-task ledgers and scatter plots lives at [stealthgoat.com/qwen4-35b-a3b-v100.html](https://stealthgoat.com/qwen4-35b-a3b-v100.html).

## Part 1: Inference Engine Throughput

All measurements below come from PCIe Tesla V100-32GB cards without NVLink. Single-card serving fits four-bit `UD-Q4_K_XL` entirely inside one card with room for long prompts. Two-card tensor parallelism on one host upgrades to eight-bit `Q8_0` while lifting single-agent decode past 300 tok/s across eight shared slots. Four-card split serving links two dual-card hosts over RoCE RDMA, expanding the shared pool to four million tokens and scaling aggregate output past 800 tok/s on write-heavy traffic.

### Single-Box Throughput (1× and 2× V100-32GB PCIe)

| Topology & Quant | Context / Pool | Workload | Measured Throughput |
| :--- | :--- | :--- | :--- |
| **1× V100 `UD-Q4_K_XL`** | 416K solo (`-c 425984`) | Solo decode | ~174 tok/s |
| **1× V100 `UD-Q4_K_XL`** | 416K solo | Verbatim code edits (default n-gram chain) | 237 tok/s |
| **1× V100 `UD-Q4_K_XL`** | 416K solo | Prefill at 75K prompt depth | **4,225 tok/s** |
| **2× V100 TP2 `Q8_0`** | 1.5M pool, 8 slots | Live coding-agent decode | **313–362 tok/s** |
| **2× V100 TP2 `Q8_0`** | 1.5M pool, 8 slots | Solo 64K prefill | **5,488 tok/s** |
| **2× V100 TP2 `Q8_0`** | 1.5M pool, 8 slots | `8 × 128K` prefill (headline / cold) | **6,060 tok/s** headline (`5,302 tok/s` cold) |

### Four-Card Split Throughput (4× V100-32GB, RoCE `TP2+TP2`, 8 Slots, 4.0M Pool)

| Benchmark | Condition / Concurrency | Measured Result |
| :--- | :--- | :--- |
| **vLLM bench (`write`, 128 in / 2,048 out)** | 1 / 4 / 8 users | **334 tok/s** (1u) · **670 tok/s** (4u) · **831 tok/s** (8u, 104/user) |
| **vLLM bench (`long`, 2,048 in / 2,048 out)** | 4 / 8 users | **491 tok/s** (4u) · **629 tok/s** (8u) |
| **32 pelicans across 8 slots (Thinking Mode)** | Real SVG output, 8 active slots | **32/32 valid SVGs**, 262,982 tokens in 255 s — **1,031 tok/s** sustained (~1,123 tok/s peak, 130–158 tok/s/user) |
| **True cold `8 × 128K` pure-read prefill** | 1,024,000 cold tokens, 0 cache/warmup | **7,172 tok/s** aggregate (142.8 s wall, 897 tok/s/user) |

### Sustained Multi-Agent Serving Telemetry

Coding agents append short tool outputs to long conversation histories, so prefix caching carries most of the real workload. Across one continuous four-card `Q8_0` campaign spanning all 202 coding tasks under [foe](https://github.com/pedapudi/foe), `qffl-v100` served over twenty thousand completions and stayed fault-free from start to finish. A follow-up four-bit `UD-Q4_K_XL` DeepSWE campaign on the same cluster completed all 113 tasks in roughly seven hours with 97.6% prompt cache reuse and zero faults.

| Serving Metric | `Q8_0` (202 Tasks, 8 Lanes) | `UD-Q4_K_XL` (113 DeepSWE Tasks, 7 Lanes) |
| :--- | :--- | :--- |
| **KV Cache Pool** | 4,194,304 tokens (512K/slot, Q8 KV, F16 index) | 4,194,304 tokens (512K/slot, Q8 KV, F16 index) |
| **Sampling Settings** | `temp 1.0`, `top_p 0.95`, `top_k 20`, 32K budget | `temp 1.0`, `top_p 0.95`, `top_k 20`, 32K budget |
| **Prompt Cache Reuse** | **96.61%** (1.649B kept vs 57.8M new) | **97.56%** (1.166B kept vs 29.1M new) |
| **Output Volume** | 24.70M tokens across 20,371 completions | 14.16M tokens across 113 tasks (7.34 h wall) |
| **Per-Stream Decode Rate** | Median **131.2 tok/s** (p90: 198.5; idle 276) | Median **118.3 tok/s** (p90: 172.9) |
| **MTP Draft Acceptance** | Median 2.20 accepted drafts/step (3.20 tok/step) | Speculative depth 3 (`mtp-Qwen4-35B-A3B-Q8_0`) |
| **Engine & Transport Faults** | **0** CUDA · **0** OOM · **0** UCX disconnects | **0** CUDA · **0** OOM · **0** UCX disconnects |

---

## Part 2: Autonomous Coding Evaluations

We evaluated Qwen4-35B-A3B end to end through the open-source [foe](https://github.com/pedapudi/foe) coding harness rather than single-turn prompts. Unlike single-loop harnesses such as `mini-swe-agent`, `foe` pairs implementation with independent assessment and bounded repair stages. That structure improves task reliability while spending more turns and output tokens per task. Every local score comes from a single pass per task with default Thinking Mode sampling and no manual retries.

### Cross-Model Comparison

The table below places our local eight-bit (`Q8_0`) and four-bit (`UD-Q4_K_XL`) Qwen4-35B-A3B runs beside official dense Qwen3.8-27B, our earlier three-bit [Qwen3.8-Flash-Next 120B run on Strata](https://stealthgoat.com/deepswe-flash-next.html), and three OpenAI frontier reference points from the [DeepSWE](https://deepswe.datacurve.ai/) and [Terminal-Bench 2.1](https://www.tbench.ai/leaderboard/terminal-bench/2.1) leaderboards.

| Model | DeepSWE v1.1 (pass@1) | DeepSWE Out Tokens (mean) | DeepSWE Turns (mean) | Terminal-Bench 2.1 (89 tasks) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B (`Q8_0`, 4× V100, `foe`)** | **64.3%** (72/112) | 121k (104k med) | 127 (112 med) | **74.7%** (65/87; 73.0% raw) |
| **Qwen4-35B-A3B (`UD-Q4_K_XL`, 4× V100, `foe`)** | **54.1%** (60/111; 53.1% raw) | 125k (108k med) | 126 (103 med) | — |
| **Qwen3.8-27B** (Dense, official) | 42.2% (model card) | — | — | 73.0% (89t, Terminus) |
| **Flash-Next 120B (`IQ3_XXS`, Strata + Pi)** | 63.4% (71/112) | 134k (117k med) | 159 (137 med) | — |
| **GPT-5.6 Luna** (max effort) | 67% ±4% (mini-swe) | 73k | 102 | 75.7% ±2.6% (89t, Codex) |
| **GPT-5.6 Sol** (max / `foe`) | 73% ±3% (mini-swe) | 60k | 61 | 90.9%* (40/44, 36t, `foe`) |
| **GPT-6 Astra** (xhigh / high) | **74%** ±3% (mini-swe) | **30k** | **29** | **87.4%** ±1.8% (89t, Codex) |

Graded scores exclude upstream container verifier errors that occurred outside the agent: one dirty-image failure on DeepSWE (`numba-stencil-boundary-modes`) and two expired Debian security mirror failures on Terminal-Bench (`qemu-alpine-ssh` and `qemu-startup`). The four-bit DeepSWE run hit two grader timeouts that also failed at eight bits, and we skipped Terminal-Bench on that checkpoint. The asterisk on GPT-5.6 Sol marks a 36-task `foe` cohort rather than the full board; on `foe`'s matched twelve-task development set, Qwen4-35B-A3B `Q8_0` resolved nine tasks against twelve for GPT-5.6 Sol. On twelve hard Terminal-Bench tasks shared with our local Qwen3.8-Flash-Next 120B setup, both models tied at ten passes apiece.

### DeepSWE Results and Quantization Impact

DeepSWE tests whether an autonomous agent can inspect an unfamiliar codebase, build a feature or fix, and pass hidden behavioral tests. At eight bits, Qwen4-35B-A3B edged out our earlier local three-bit Qwen3.8-Flash-Next 120B run and jumped more than twenty points ahead of dense Qwen3.8-27B. Resolved and unresolved tasks spent almost the same median time and token budget across eight parallel lanes.

Dropping from `Q8_0` to Unsloth's four-bit `UD-Q4_K_XL` cost roughly ten percentage points on the identical queue. Most of that drop came from narrow edge-case misses rather than broken tool usage. Seventeen of the twenty-three tasks that passed only at eight bits missed by just one or two tests while spending almost the same output token volume per task.

### Terminal-Bench 2.1 Results

Terminal-Bench tests self-contained systems programming, cryptography, compilers, and shell debugging inside isolated containers. At eight bits, Qwen4-35B-A3B matched dense Qwen3.8-27B's raw score and sat right beside GPT-5.6 Luna once broken upstream verifier mirrors were excluded. It solved every easy task, most graded medium tasks, and over half of the hard tier, including a Windows 3.11 emulator install, differential and linear cryptanalysis, an OCaml garbage collector fix, a custom MIPS interpreter, and regex chess.

Unlike DeepSWE, token spend separated passing and failing Terminal-Bench runs cleanly. Passing runs finished quickly in a median of eight minutes, while failing runs spent more than three times as long searching down unproductive paths.

### Limits and Reproducibility

Legitimate misses across both benchmarks point to reasoning depth rather than harness instability. On Terminal-Bench, recovering hidden neural network weights timed out under a brute-force solver, and building Doom for MIPS fell one check short. Compared with frontier cloud models, Qwen4-35B-A3B still spends more turns and tokens to reach a lower ceiling, reflecting both its small active parameter count and `foe`'s multi-stage review loop.

The four-card `Q8_0` campaign used this leader launch command over RoCE RDMA (`UCX_TLS=rc_x,self`), paired with the `fnfl-drive stage` follower command in [`README.md`](README.md):

```sh
llama-server --host 0.0.0.0 --port 8190 \
  -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -md mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-draft-subset models/draft-vocab-qwen3.8-flash-next.txt \
  -np 8 -c 4194304 --jinja --metrics --slot-prompt-similarity 0.5 \
  --fnfl-kv-format q8 --fnfl-draft-kv-format auto --fnfl-index-format f16 \
  --fnfl-spec-d 3 --fnfl-draft-attention dense \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 --reasoning-budget 32768 \
  --fnfl-split-layer 24 --fnfl-split-addr <FOLLOWER_IP> --fnfl-split-port 13371
```
