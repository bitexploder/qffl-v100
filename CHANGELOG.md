# Changelog

All user-visible changes to QFFL (`qffl-v100`), newest first.

## Unreleased (`main`)

No flag or launch changes are required for existing `Q8_0` or `UD-Q4_K_XL` servers. Rebuild `llama-server` and `fnfl-drive` from `main` to pick up these fixes.

### Three-bit model support

- Added native support for three-bit `GSQ-RCO IQ3_XXS` checkpoints, including `IQ1_M` and `IQ2`/`IQ3` expert down-projection kernels and `BF16` embedding and key-value paths.

### Multi-user decode and prefill fixes

- **Stopped joint CUDA Graph thrashing under changing concurrency.** Previously, adding or dropping an active user forced the server to recapture joint decode graphs repeatedly, stalling all active streams. The runtime now keys joint graphs by active batch shape and rebinds them in place.
- **Fixed peer-to-peer graph capture ordering and 5-to-8-user expert batching.** Grouped Mixture-of-Experts decode now scales cleanly across five to eight active slots without capture-order bugs on multi-card splits.
- **Made the prefill graph cache invariant across prompt chunk rungs.** Prompts of varying lengths now reuse cached prefill graphs instead of triggering fresh captures on every chunk size, and the prefill ladder scales cleanly across all supported quants.

## v3 (2026-12-11)

- Added single-card resident serving (`--fnfl-single-resident`) for four-bit `UD-Q4_K_XL` with up to 416K solo context or two to four shared slots.
- Added four-card two-host `TP2+TP2` split serving over RoCE RDMA or TCP, expanding the shared key-value pool to four million tokens across up to sixteen slots.
- Raised the per-slot context ceiling to one million tokens on two-card and four-card setups.
- Cut key-value memory overhead with eight-bit draft caches and half-precision (`--fnfl-index-format f16`) sparse-attention summaries, and sped up Volta prefill with eight-warp `sm_70` tiles.
- Added zero-idle-VRAM host-streamed vision (`--fnfl-mmproj-host --fnfl-mmproj-host-stream`) for up to sixteen images per request alongside built-in Thinking Mode sampling defaults.
- Enabled the gated host n-gram draft chain by default, added Prometheus draft telemetry on `/metrics`, added optional adaptive draft depth, and supported abliterated `UD-Q4_K_XL` weights.

## v2 (2026-12-10)

- Added eight-bit `Q8_0` support alongside `UD-Q4_K_XL` from the same binary, making `Q8_0` the recommended checkpoint for two-card and four-card setups.
- Moved dense layers and Mixture-of-Experts routing onto FP16 Volta Tensor Core paths.
- Fixed compatibility with the bundled web UI.

## Preview (2026-12-09)

- Initial public release of QFFL for Qwen4-35B-A3B (`UD-Q4_K_XL` with the `Q8_0` MTP draft head) on two Tesla V100 GPUs.
