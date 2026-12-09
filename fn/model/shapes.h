#pragma once

// QFFL model shapes (qwen4exp: Qwen4-35B-A3B).

#include <cstdint>

namespace fn {

constexpr const char * arch = "qwen4exp";

constexpr bool is_qwen4_35b = true;

constexpr int32_t n_layer = 40;
constexpr int32_t n_embd = 2048; // D
constexpr int32_t n_ctx_train = 1048576;

constexpr int32_t n_hc = 4; // hyper-connection streams
constexpr int32_t n_hc_lowrank = 256;

constexpr int32_t n_head = 16;
constexpr int32_t n_head_kv = 2;
constexpr int32_t n_embd_head = 256; // key and value length
constexpr int32_t full_attn_interval = 4;

constexpr int32_t n_expert = 256;
constexpr int32_t n_expert_used = 8;
constexpr int32_t n_ff_expert = 512;
constexpr int32_t n_ff_shared = 512;

constexpr int32_t ssm_d_conv = 4;
constexpr int32_t ssm_d_state = 128;
constexpr int32_t ssm_n_group = 16;
constexpr int32_t ssm_dt_rank = 32;
constexpr int32_t ssm_d_inner = 4096;
constexpr int32_t ple_head_dim_model = 128;

constexpr float rms_eps = 1e-6f;

static_assert(n_layer % full_attn_interval == 0, "full-attention layers must tile the layer sequence");
static_assert(n_head % n_head_kv == 0, "query heads must group over the KV heads");

} // namespace fn
