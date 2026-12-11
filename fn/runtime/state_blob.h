#pragma once

// QFFL12 (s1, fixed): host-only wire format, pooled-VMM eligibility checks, and RAM-budgeted eviction-only
// state cache policy for saving/adopting idle slot engine state across GPU evictions.
//
// Five QFFL12 fixes over upstream 5c73996:
//   1. Pooled -np 2..8 VMM kv_pool support: verify live_bytes >= needed (not == full slot capacity) on dump,
//      and call kv_pool::ensure() before H2D copy on adopt.
//   2. Compact blobs: omit redundant "GDN state" and "convolution histories" classes (already carried in
//      ctx_cls_state's compact checkpoint) and prefix-slice QSA "summaries" to [0..ceil_tile(cnt/4)).
//   3. Eviction-only capture: never dump on idle turn release(); dump only on kv_pool reclaim or diverged slot
//      overwrite when held >= 1024 and not already covered by another live slot or cache entry.
//   4. Unified Tier-2 host-RAM budget: plug directly into QFFL11b's host_ram_budget (MemAvailable - ple_bytes - 2 GiB),
//      LRU-evicting s1 blobs first so the host PLE table stays resident on 30.5 GiB hosts.
//   5. QFFL 40-layer / 2048-dim shapes (no hardcoded 48/2560 assumptions).

#include "fn/model/state.h"
#include "fn/runtime/host_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::runtime {

constexpr uint32_t ctx_blob_magic   = 0x464E4358u;  // "FNCX"
constexpr uint32_t ctx_blob_version = 3;            // v3: K1 tail keys in compact state, K4 draft_kv_fmt, K5 idx_fmt
constexpr int32_t  ctx_cls_state    = -1;           // compact checkpoint bytes per card
constexpr int32_t  ctx_sec_align    = 64;

enum class ctx_kv_fmt : int32_t { unknown = 0, resident_bf16 = 1, resident_q8 = 2, host_tier = 3 };

struct ctx_blob_head {
    uint32_t magic        = ctx_blob_magic;
    uint32_t version      = ctx_blob_version;
    int32_t  fmt          = 0;   // ctx_kv_fmt
    int32_t  draft_kv_fmt = 0;   // QFFL-KVM1 K4: 0 = f16, 1 = q8
    int64_t  cells        = 0;   // slot logical capacity at dump (state_params::n_cells)
    int64_t  n            = 0;   // processed tokens dumped: 1 .. cells
    uint64_t key          = 0;   // prompt_key over the n tokens
    int64_t  draft_n      = 0;
    int64_t  index_n      = 0;
    int64_t  prompt_len   = 0;
    uint32_t cur          = 0;
    int32_t  gdn_steps    = -1;  // ME11 committed live record count (0..5)
    int64_t  state_bytes  = 0;   // compact checkpoint bytes per card at dump
    int32_t  n_secs       = 0;
    int32_t  idx_fmt      = 0;   // QFFL-KVM1 K5: 0 = f32, 1 = f16
};

struct ctx_blob_sec {
    int32_t cls    = 0;   // index into ctx_class_names(), or ctx_cls_state
    int32_t part   = 0;   // index into buffer_class::parts (0 for ctx_cls_state)
    int32_t card   = 0;   // 0 or 1
    int64_t cap    = 0;   // part's full capacity bytes on this card at dump
    int64_t bytes  = 0;   // payload bytes stored in this blob
    int64_t offset = 0;   // byte offset from blob start
};

// Canonical KV/index classes that travel with a state blob.
// "GDN state" and "convolution histories" are deliberately omitted because ctx_cls_state already carries the
// exact committed GDN bank, live ME11 records, GDN conv history, PLE conv history, and draft carry.
const std::vector<const char *> & ctx_class_names();

enum class ctx_part_mode { skip, whole, rows_n, rows_draft, rows_index, summaries_n, summaries_index };
ctx_part_mode ctx_part_dump_mode(const std::string & cls, const std::string & part);

// Prefix-sliced QSA summary bytes covering `cells` tokens (whole 32-block tiles: 16,384 B F32 or 8,192 B F16).
int64_t ctx_summary_prefix_bytes(int64_t cells, bool idx_f16 = false);

struct ctx_rows {
    int64_t n = 0, draft_n = 0, index_n = 0;
};

bool ctx_blob_plan(std::vector<ctx_blob_sec> & secs, int64_t & total,
                   const std::vector<const model::buffer_class *> & classes, int64_t cells,
                   const ctx_rows & rows, int64_t state_bytes, std::string & err, bool idx_f16 = false);

void ctx_blob_write(uint8_t * dst, const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs);
bool ctx_blob_read(const uint8_t * blob, int64_t total, ctx_blob_head & head,
                   std::vector<ctx_blob_sec> & secs, std::string & err);

inline int64_t ctx_blob_table_bytes(int32_t n_secs) {
    return 256 + int64_t(n_secs) * int64_t(sizeof(ctx_blob_sec));
}

inline uint64_t ctx_blob_align(int64_t v) {
    return (uint64_t(v) + (ctx_sec_align - 1)) & ~uint64_t(ctx_sec_align - 1);
}

bool ctx_blob_adopt_check(const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs,
                          const std::vector<const model::buffer_class *> & classes, int64_t cells,
                          ctx_kv_fmt fmt, int64_t state_bytes, std::string & err, int32_t draft_kv_fmt = 0,
                          int32_t idx_fmt = 0);

// Pooled-VMM live-bytes check: every non-state section with bytes > 0 must have mapped live_bytes >= sec.bytes
// (passes on -np 2..8 VMM kv_pool slots even when live_bytes < full slot capacity).
using ctx_live_bytes_fn = int64_t (*)(int32_t cls, int32_t part, int32_t card, void * user);
bool ctx_blob_check_live_bytes(const std::vector<ctx_blob_sec> & secs, ctx_live_bytes_fn fn, void * user,
                               std::string & err);

// ---- Eviction-only RAM state cache book (shared by server-context.cpp and DAMP unit tests) ----

struct state_cache_entry {
    std::vector<uint8_t> blob;
    std::vector<int32_t> tokens;
    int64_t              t_last = 0;
    int32_t              pins   = 0;  // >0 while adopt is in flight (immune to re-entrant LRU eviction)
};

class state_cache_book {
  public:
    static constexpr int64_t min_evict_tokens = 1024;

    int64_t total_bytes() const { return total_bytes_; }
    size_t  size() const { return entries_.size(); }

    // Effective RAM ceiling in bytes: min(user_cap_bytes, max(0, slack) + cur_tier2_bytes).
    // user_cap_bytes < 0 means no explicit user cap (bounded solely by host_ram_budget).
    // user_cap_bytes == 0 disables caching.
    static int64_t effective_budget_bytes(const host_ram_budget & budget, int64_t user_cap_bytes,
                                          int64_t cur_tier2_bytes);

    // Eviction-only dump gate: returns false on idle turn release (!is_eviction), when held_tokens < 1024,
    // when another live GPU slot already holds [0..held_tokens), or when an identical token sequence is already cached.
    bool should_dump(const std::vector<int32_t> & tokens, bool is_eviction, bool covered_by_other_slot) const;

    // LRU-evict oldest unpinned entries until total_bytes() + want_bytes fits within effective_budget_bytes().
    // Returns true if room is available, false if want_bytes cannot fit without intruding on PLE headroom.
    bool make_room(const host_ram_budget & budget, int64_t user_cap_bytes, int64_t want_bytes,
                   int32_t * n_evicted = nullptr);

    // Insert or replace an entry (caller calls make_room first).
    void put(std::shared_ptr<state_cache_entry> entry);

    // Find the deepest cached entry whose tokens are a strict prefix of task_tokens and deeper than n_slot_held.
    std::shared_ptr<state_cache_entry> find_deepest_prefix(const std::vector<int32_t> & task_tokens,
                                                           size_t                       n_slot_held) const;

    bool contains_tokens(const std::vector<int32_t> & tokens) const;

    void clear() {
        entries_.clear();
        total_bytes_ = 0;
    }

  private:
    std::vector<std::shared_ptr<state_cache_entry>> entries_;
    int64_t                                         total_bytes_ = 0;
};

// DAMP host-only behavioral test suite (ex-cpu-test state-blob, 0 GPU).
bool ctx_blob_self_test(std::string & report);

}  // namespace fn::runtime
