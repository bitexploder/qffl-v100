// QFFL12 (s1, fixed): host-only wire format, pooled-VMM eligibility checks, RAM-budgeted state cache policy,
// and DAMP host behavioral tests (no CUDA dependency).
#include "fn/runtime/state_blob.h"

#include "fn/kernels/qsa/qsa.h"
#include "fn/model/shapes.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace fn::runtime {

const std::vector<const char *> & ctx_class_names() {
    // Omitted vs upstream 5c73996: "GDN state" and "convolution histories" (both are already carried compactly in
    // ctx_cls_state via checkpoint_compact_bytes, eliminating ~274 MiB of dead bloat per blob on QFFL).
    static const std::vector<const char *> names = {
        "target KV (K0)",
        "target index keys and summaries",
        "target index keys (ME6)",
        "draft KV (F16)",
        "draft index (SP2)",
        "draft index keys (ME6)",
    };
    return names;
}

namespace {

bool wname(const std::string & name, const char * w) {
    const size_t lw = std::strlen(w);
    return name.size() > lw && name[name.size() - lw - 1] == ' ' &&
           name.compare(name.size() - lw, lw, w) == 0;
}

}  // namespace

ctx_part_mode ctx_part_dump_mode(const std::string & cls, const std::string & part) {
    if (part.size() >= 4 && part.compare(part.size() - 4, 4, "copy") == 0) {
        return ctx_part_mode::skip;  // draft indexer weight copies belong to the load, not a prompt
    }
    if (part == "select depth") {
        return ctx_part_mode::whole;  // 4-byte scalar
    }
    if (wname(part, "summaries")) {
        // QFFL12 Fix 2: prefix-slice summaries to [0..ceil_tile(cnt/4)) instead of full max-context capacity
        return cls.find("draft") != std::string::npos ? ctx_part_mode::summaries_index : ctx_part_mode::summaries_n;
    }
    if (wname(part, "K") || wname(part, "V") || wname(part, "keys") || wname(part, "scales")) {
        if (cls.find("draft") != std::string::npos) {
            return ctx_part_mode::rows_draft;
        }
        if (cls.find("index") != std::string::npos) {
            return ctx_part_mode::rows_index;
        }
        return ctx_part_mode::rows_n;
    }
    return ctx_part_mode::whole;
}

int64_t ctx_summary_prefix_bytes(int64_t cells, bool idx_f16) {
    if (cells <= 0) {
        return 0;
    }
    const int64_t blocks     = (cells + fn::qsa::ratio - 1) / fn::qsa::ratio;
    const int64_t tiles      = (blocks + fn::qsa::tile_blocks - 1) / fn::qsa::tile_blocks;
    const int64_t tile_bytes = int64_t(fn::qsa::tile_blocks) * fn::qsa::head_dim * (idx_f16 ? 2 : 4);
    return tiles * tile_bytes;
}

bool ctx_blob_plan(std::vector<ctx_blob_sec> & secs, int64_t & total,
                   const std::vector<const model::buffer_class *> & classes, int64_t cells,
                   const ctx_rows & rows, int64_t state_bytes, std::string & err, bool idx_f16) {
    secs.clear();
    total = 0;
    if (cells < 1 || rows.n < 1 || rows.n > cells || rows.draft_n < 0 || rows.draft_n > cells ||
        rows.index_n < 0 || rows.index_n > cells) {
        err = "state blob: rows n " + std::to_string(rows.n) + " / draft " + std::to_string(rows.draft_n) +
              " / index " + std::to_string(rows.index_n) + " outside 0 .. cells " + std::to_string(cells);
        return false;
    }
    if (state_bytes < 0) {
        err = "state blob: negative state bytes";
        return false;
    }
    const auto & names = ctx_class_names();
    if (classes.size() != names.size()) {
        err = "state blob: " + std::to_string(classes.size()) + " classes for " + std::to_string(names.size()) +
              " names";
        return false;
    }
    const auto emit = [&](int32_t cls, int32_t part, int32_t card, int64_t cap, int64_t bytes) {
        secs.push_back(ctx_blob_sec{cls, part, card, cap, std::max<int64_t>(0, bytes), -1});
    };

    const int32_t cards = state_bytes > 0 ? 2 : 0;
    for (int32_t c = 0; c < cards; ++c) {
        emit(ctx_cls_state, 0, c, state_bytes, state_bytes);
    }

    for (size_t i = 0; i < classes.size(); ++i) {
        const model::buffer_class * bc = classes[i];
        if (bc == nullptr) {
            continue;
        }
        bool any_cap = false;
        for (size_t p = 0; p < bc->parts.size(); ++p) {
            const ctx_part_mode mode = ctx_part_dump_mode(names[i], bc->parts[p].name);
            if (mode == ctx_part_mode::skip) {
                continue;
            }
            for (int32_t c = 0; c < 2; ++c) {
                const int64_t cap = bc->parts[p].bytes[c];
                if (cap <= 0) {
                    continue;
                }
                any_cap = true;
                int64_t bytes = 0;
                if (mode == ctx_part_mode::whole) {
                    bytes = cap;
                } else if (mode == ctx_part_mode::summaries_n || mode == ctx_part_mode::summaries_index) {
                    const int64_t cnt = (mode == ctx_part_mode::summaries_n) ? rows.n : rows.index_n;
                    bytes             = std::min<int64_t>(cap, ctx_summary_prefix_bytes(cnt, idx_f16));
                } else {
                    const int64_t cnt = mode == ctx_part_mode::rows_n     ? rows.n
                                      : mode == ctx_part_mode::rows_draft ? rows.draft_n
                                                                          : rows.index_n;
                    if (cap % cells != 0) {
                        err = "state blob: " + std::string(names[i]) + " / " + bc->parts[p].name + " cap " +
                              std::to_string(cap) + " is not a multiple of cells " + std::to_string(cells);
                        secs.clear();
                        return false;
                    }
                    bytes = (cap / cells) * cnt;
                }
                if (bytes > 0) {
                    emit(static_cast<int32_t>(i), static_cast<int32_t>(p), c, cap, bytes);
                }
            }
        }
        if (!any_cap && !bc->parts.empty()) {
            err = "state blob: class " + std::string(names[i]) + " has no non-empty parts";
            secs.clear();
            return false;
        }
    }

    int64_t off = static_cast<int64_t>(ctx_blob_align(ctx_blob_table_bytes(static_cast<int32_t>(secs.size()))));
    for (ctx_blob_sec & s : secs) {
        s.offset = off;
        off      = static_cast<int64_t>(ctx_blob_align(off + s.bytes));
    }
    total = off;
    return true;
}

void ctx_blob_write(uint8_t * dst, const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs) {
    ctx_blob_head h = head;
    h.magic         = ctx_blob_magic;
    h.version       = ctx_blob_version;
    h.n_secs        = static_cast<int32_t>(secs.size());
    std::memset(dst, 0, size_t(ctx_blob_table_bytes(h.n_secs)));
    std::memcpy(dst, &h, sizeof(h));
    if (!secs.empty()) {
        std::memcpy(dst + 256, secs.data(), secs.size() * sizeof(ctx_blob_sec));
    }
}

bool ctx_blob_read(const uint8_t * blob, int64_t total, ctx_blob_head & head,
                   std::vector<ctx_blob_sec> & secs, std::string & err) {
    secs.clear();
    if (blob == nullptr || total < 256) {
        err = "state blob: truncated header";
        return false;
    }
    std::memcpy(&head, blob, sizeof(head));
    if (head.magic != ctx_blob_magic) {
        err = "state blob: bad magic";
        return false;
    }
    if (head.version != ctx_blob_version) {
        err = "state blob: unsupported version " + std::to_string(head.version) + " (want " +
              std::to_string(ctx_blob_version) + ")";
        return false;
    }
    if (head.n_secs < 0 || head.n_secs > 4096) {
        err = "state blob: invalid section count " + std::to_string(head.n_secs);
        return false;
    }
    const int64_t tbl_end = ctx_blob_table_bytes(head.n_secs);
    if (tbl_end > total) {
        err = "state blob: truncated section table";
        return false;
    }
    secs.resize(size_t(head.n_secs));
    if (!secs.empty()) {
        std::memcpy(secs.data(), blob + 256, secs.size() * sizeof(ctx_blob_sec));
    }
    int64_t prev = static_cast<int64_t>(ctx_blob_align(tbl_end));
    for (size_t i = 0; i < secs.size(); ++i) {
        const ctx_blob_sec & s = secs[i];
        if (s.card < 0 || s.card > 1 || s.bytes < 0 || s.cap < s.bytes || s.offset < prev ||
            (s.offset & (ctx_sec_align - 1)) != 0 || s.offset + s.bytes > total) {
            err = "state blob: invalid section " + std::to_string(i);
            secs.clear();
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (secs[j].cls == s.cls && secs[j].part == s.part && secs[j].card == s.card) {
                err = "state blob: duplicate section (" + std::to_string(s.cls) + ", " + std::to_string(s.part) +
                      ", " + std::to_string(s.card) + ")";
                secs.clear();
                return false;
            }
        }
        prev = static_cast<int64_t>(ctx_blob_align(s.offset + s.bytes));
    }
    return true;
}

bool ctx_blob_adopt_check(const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs,
                          const std::vector<const model::buffer_class *> & classes, int64_t cells,
                          ctx_kv_fmt fmt, int64_t state_bytes, std::string & err, int32_t draft_kv_fmt,
                          int32_t idx_fmt) {
    if (head.fmt != static_cast<int32_t>(fmt)) {
        err = "state adopt: KV format mismatch";
        return false;
    }
    if (head.draft_kv_fmt != draft_kv_fmt) {
        err = "state adopt: draft KV format mismatch";
        return false;
    }
    if (head.idx_fmt != idx_fmt) {
        err = "state adopt: index summary format mismatch";
        return false;
    }
    if (head.cells != cells) {
        err = "state adopt: blob cells " + std::to_string(head.cells) + " != engine cells " + std::to_string(cells);
        return false;
    }
    if (head.state_bytes != state_bytes) {
        err = "state adopt: blob state bytes " + std::to_string(head.state_bytes) + " != engine " +
              std::to_string(state_bytes);
        return false;
    }
    if (head.n < 1 || head.n > cells) {
        err = "state adopt: blob n " + std::to_string(head.n) + " outside 1 .. " + std::to_string(cells);
        return false;
    }
    // Re-plan with the adopting engine's classes and compare the exact section table (minus offsets).
    std::vector<ctx_blob_sec> want;
    int64_t                   want_total = 0;
    const ctx_rows            rows{head.n, head.draft_n, head.index_n};
    if (!ctx_blob_plan(want, want_total, classes, cells, rows, state_bytes, err, idx_fmt != 0)) {
        return false;
    }
    // If the adopting engine has a draft KV class, the blob must actually carry draft rows (head.draft_n > 0)
    // whenever draft_n == 0 would omit the draft KV sections.
    if (classes.size() > 3 && classes[3] != nullptr && head.draft_n <= 0) {
        err = "state adopt: cold draft (draft_n == 0) cannot adopt into a draft-enabled engine";
        return false;
    }
    if (secs.size() != want.size()) {
        err = "state adopt: section count " + std::to_string(secs.size()) + " != expected " +
              std::to_string(want.size());
        return false;
    }
    for (size_t i = 0; i < secs.size(); ++i) {
        if (secs[i].cls != want[i].cls || secs[i].part != want[i].part || secs[i].card != want[i].card ||
            secs[i].cap != want[i].cap || secs[i].bytes != want[i].bytes) {
            err = "state adopt: section " + std::to_string(i) + " shape mismatch";
            return false;
        }
    }
    return true;
}

bool ctx_blob_check_live_bytes(const std::vector<ctx_blob_sec> & secs, ctx_live_bytes_fn fn, void * user,
                               std::string & err) {
    if (fn == nullptr) {
        err = "state blob: null live_bytes callback";
        return false;
    }
    const auto & names = ctx_class_names();
    for (const ctx_blob_sec & s : secs) {
        if (s.cls == ctx_cls_state || s.bytes <= 0) {
            continue;
        }
        const int64_t live = fn(s.cls, s.part, s.card, user);
        if (live < s.bytes) {
            err = "state blob: " + std::string(names[size_t(s.cls)]) + " part " + std::to_string(s.part) +
                  " card " + std::to_string(s.card) + " mapped live_bytes " + std::to_string(live) +
                  " < needed " + std::to_string(s.bytes);
            return false;
        }
    }
    return true;
}

// ---- Eviction-only RAM state cache book ----

int64_t state_cache_book::effective_budget_bytes(const host_ram_budget & budget, int64_t user_cap_bytes,
                                                 int64_t cur_tier2_bytes) {
    if (user_cap_bytes == 0) {
        return 0;
    }
    const int64_t slack = budget.slack_bytes(0);
    if (slack < 0 && cur_tier2_bytes <= 0) {
        return 0;
    }
    // MemAvailable already reflects cur_tier2_bytes of resident anonymous pages; adding cur_tier2_bytes back yields
    // the total Tier-2 ceiling that keeps MemAvailable - ple_bytes - headroom >= 0.
    const int64_t host_cap = std::max<int64_t>(0, slack + cur_tier2_bytes);
    if (user_cap_bytes < 0) {
        return host_cap;
    }
    return std::min<int64_t>(user_cap_bytes, host_cap);
}

bool state_cache_book::contains_tokens(const std::vector<int32_t> & tokens) const {
    for (const auto & e : entries_) {
        if (e && e->tokens == tokens) {
            return true;
        }
    }
    return false;
}

bool state_cache_book::should_dump(const std::vector<int32_t> & tokens, bool is_eviction,
                                   bool covered_by_other_slot) const {
    if (!is_eviction) {
        return false;  // QFFL12 Fix 3: never dump on idle turn release
    }
    if (static_cast<int64_t>(tokens.size()) < min_evict_tokens) {
        return false;  // short prompts (< 1024 tokens) re-prefill in milliseconds; don't churn RAM
    }
    if (covered_by_other_slot) {
        return false;  // another live GPU slot already holds [0..n)
    }
    if (contains_tokens(tokens)) {
        return false;  // exact prefix already cached in RAM
    }
    return true;
}

bool state_cache_book::make_room(const host_ram_budget & budget, int64_t user_cap_bytes, int64_t want_bytes,
                                 int32_t * n_evicted) {
    if (n_evicted != nullptr) {
        *n_evicted = 0;
    }
    if (want_bytes < 0) {
        return false;
    }
    const int64_t cap = effective_budget_bytes(budget, user_cap_bytes, total_bytes_);
    if (want_bytes > cap) {
        return false;  // single blob exceeds total PLE-safe budget; skip gracefully
    }
    while (total_bytes_ + want_bytes > cap) {
        size_t victim = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (!entries_[i] || entries_[i]->pins > 0) {
                continue;
            }
            if (victim == entries_.size() || entries_[i]->t_last < entries_[victim]->t_last) {
                victim = i;
            }
        }
        if (victim == entries_.size()) {
            return false;  // all remaining entries are pinned in-flight
        }
        total_bytes_ -= static_cast<int64_t>(entries_[victim]->blob.size());
        entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
        if (n_evicted != nullptr) {
            ++(*n_evicted);
        }
    }
    return total_bytes_ + want_bytes <= cap;
}

void state_cache_book::put(std::shared_ptr<state_cache_entry> entry) {
    if (!entry) {
        return;
    }
    for (auto & x : entries_) {
        if (x && x->tokens == entry->tokens) {
            total_bytes_ -= static_cast<int64_t>(x->blob.size());
            x = std::move(entry);
            total_bytes_ += static_cast<int64_t>(x->blob.size());
            return;
        }
    }
    total_bytes_ += static_cast<int64_t>(entry->blob.size());
    entries_.push_back(std::move(entry));
}

std::shared_ptr<state_cache_entry> state_cache_book::find_deepest_prefix(const std::vector<int32_t> & task_tokens,
                                                                         size_t                       n_slot_held) const {
    std::shared_ptr<state_cache_entry> best;
    for (const auto & e : entries_) {
        if (!e || e->tokens.empty() || e->tokens.size() >= task_tokens.size()) {
            continue;  // must be a strict prefix so at least 1 fresh token remains to prefill
        }
        if (e->tokens.size() <= n_slot_held) {
            continue;  // the target GPU slot already covers at least this depth
        }
        if (!std::equal(e->tokens.begin(), e->tokens.end(), task_tokens.begin())) {
            continue;
        }
        if (!best || e->tokens.size() > best->tokens.size()) {
            best = e;
        }
    }
    return best;
}

// ---- DAMP Host Behavioral Tests (0 GPU) ----

bool ctx_blob_self_test(std::string & report) {
    int32_t failed = 0;
    const auto check = [&](const char * behavior, bool ok, const std::string & detail = {}) {
        report += std::string(ok ? "PASS" : "FAIL") + " state-blob: " + behavior +
                  (detail.empty() ? "" : " (" + detail + ")") + "\n";
        if (!ok) {
            ++failed;
        }
    };

    // Build real QFFL 40-layer / 2048-dim state classes (no mocks of layer counts or shapes)
    model::state_params sp;
    sp.n_cells         = 262144;
    sp.n_slots         = 8;
    sp.kv_q8           = true;
    sp.ple_conv_kernel = 4;
    sp.ple_ngram       = 3;
    const std::vector<model::buffer_class> all_cls = model::state_classes(sp);
    const auto find_cls = [&](const char * name) -> const model::buffer_class * {
        for (const auto & bc : all_cls) {
            if (bc.name == name) {
                return &bc;
            }
        }
        return nullptr;
    };
    std::vector<const model::buffer_class *> qffl_cls;
    for (const char * name : ctx_class_names()) {
        qffl_cls.push_back(find_cls(name));
    }
    const int64_t ck_bytes_g0 = model::checkpoint_bytes(sp) - int64_t(sp.win.gdn_layers()) * 5 * model::gdn_record_step_bytes;

    // 1. Round-trip serialization/deserialization at QFFL 40-layer / 2048-dim Q8 KV shapes
    {
        std::vector<ctx_blob_sec> secs;
        int64_t                   total = 0;
        std::string               err;
        const ctx_rows            rows{2048, 2048, 2048};
        const bool planned = ctx_blob_plan(secs, total, qffl_cls, sp.n_cells, rows, ck_bytes_g0, err);
        std::vector<uint8_t> buf(size_t(ctx_blob_align(ctx_blob_table_bytes(static_cast<int32_t>(secs.size())))), 0);
        ctx_blob_head h;
        h.fmt         = static_cast<int32_t>(ctx_kv_fmt::resident_q8);
        h.cells       = sp.n_cells;
        h.n           = rows.n;
        h.draft_n     = rows.draft_n;
        h.index_n     = rows.index_n;
        h.key         = 0x123456789abcdef0ull;
        h.cur         = 1;
        h.gdn_steps   = 0;
        h.state_bytes = ck_bytes_g0;
        ctx_blob_write(buf.data(), h, secs);

        ctx_blob_head             h2;
        std::vector<ctx_blob_sec> s2;
        // Validate header & section table directly against total payload size
        const bool read_ok  = ctx_blob_read(buf.data(), total, h2, s2, err);
        const bool match_ok = read_ok && h2.n == 2048 && h2.draft_n == 2048 && h2.index_n == 2048 &&
                              h2.key == h.key && h2.cells == 262144 && s2.size() == secs.size() &&
                              std::memcmp(s2.data(), secs.data(), s2.size() * sizeof(ctx_blob_sec)) == 0;
        const bool adopt_ok = match_ok && ctx_blob_adopt_check(h2, s2, qffl_cls, sp.n_cells,
                                                               ctx_kv_fmt::resident_q8, ck_bytes_g0, err);
        const bool fmt_refused = !ctx_blob_adopt_check(h2, s2, qffl_cls, sp.n_cells,
                                                       ctx_kv_fmt::resident_bf16, ck_bytes_g0, err);
        const bool cells_refused = !ctx_blob_adopt_check(h2, s2, qffl_cls, 131072,
                                                         ctx_kv_fmt::resident_q8, ck_bytes_g0, err);
        check("round-trip at QFFL 40-layer/2048-dim Q8 KV shapes accepts matching engine and refuses fmt/cells mismatch",
              planned && match_ok && adopt_ok && fmt_refused && cells_refused,
              "n=2048 total=" + std::to_string(total / (1024 * 1024)) + " MiB secs=" + std::to_string(secs.size()));
    }

    // 2. Compact blob size proof: no redundant GDN/conv classes, and summaries prefix-sliced (not 262K full-context)
    {
        bool has_gdn_or_conv = false;
        for (const char * name : ctx_class_names()) {
            if (std::strcmp(name, "GDN state") == 0 || std::strcmp(name, "convolution histories") == 0) {
                has_gdn_or_conv = true;
            }
        }
        std::vector<ctx_blob_sec> secs;
        int64_t                   total = 0;
        std::string               err;
        const bool planned = ctx_blob_plan(secs, total, qffl_cls, sp.n_cells, ctx_rows{2048, 2048, 2048},
                                           ck_bytes_g0, err);
        int64_t sum_bytes = 0;
        for (const ctx_blob_sec & s : secs) {
            if (s.cls >= 0 && wname(qffl_cls[size_t(s.cls)]->parts[size_t(s.part)].name, "summaries")) {
                sum_bytes += s.bytes;
            }
        }
        // QFFL-KVM1 K1+K2: default dense draft has 10 target QSA summary buffers (0 draft summaries, 0 raw key buffers).
        int32_t sum_count = 0;
        int32_t raw_key_count = 0;
        for (const ctx_blob_sec & s : secs) {
            if (s.cls >= 0) {
                const std::string & pn = qffl_cls[size_t(s.cls)]->parts[size_t(s.part)].name;
                if (wname(pn, "summaries")) {
                    ++sum_count;
                }
                if (wname(pn, "keys")) {
                    ++raw_key_count;
                }
            }
        }
        const int64_t want_sum_bytes = 10LL * ctx_summary_prefix_bytes(2048, false);
        const bool    compact_ok     = planned && !has_gdn_or_conv && raw_key_count == 0 && sum_count == 10 &&
                                       sum_bytes == want_sum_bytes && total < int64_t(100) * 1024 * 1024;
        check("compact dense blob omits GDN/conv & raw keys and has 10 prefix-sliced summary buffers",
              compact_ok,
              "total=" + std::to_string(total / (1024 * 1024)) + " MiB, summaries=" +
                  std::to_string(sum_bytes / 1024) + " KiB, sum_count=" + std::to_string(sum_count) +
                  ", raw_keys=" + std::to_string(raw_key_count));

        // Explicit sparse + Q8 draft + F16 summaries coverage & format-mismatch refusals (K2 + K4 + K5)
        model::state_params sp2 = sp;
        sp2.draft_sparse = true;
        sp2.draft_kv_q8  = true;
        sp2.idx_f16      = true;
        const std::vector<model::buffer_class> cls2_all = model::state_classes(sp2);
        std::vector<const model::buffer_class *> cls2;
        for (const char * name : ctx_class_names()) {
            const model::buffer_class * found = nullptr;
            for (const auto & bc : cls2_all) {
                if (bc.name == name) {
                    found = &bc;
                    break;
                }
            }
            cls2.push_back(found);
        }
        std::vector<ctx_blob_sec> secs2;
        int64_t total2 = 0;
        const int64_t ck2 = model::checkpoint_bytes(sp2) - int64_t(sp2.win.gdn_layers()) * 5 * model::gdn_record_step_bytes;
        const bool p2 = ctx_blob_plan(secs2, total2, cls2, sp2.n_cells, ctx_rows{2048, 2048, 2048}, ck2, err, true);
        int32_t sum2_count = 0, raw2_count = 0;
        int64_t sum2_bytes = 0;
        for (const ctx_blob_sec & s : secs2) {
            if (s.cls >= 0) {
                const std::string & pn = cls2[size_t(s.cls)]->parts[size_t(s.part)].name;
                if (wname(pn, "summaries")) {
                    ++sum2_count;
                    sum2_bytes += s.bytes;
                }
                if (wname(pn, "keys")) {
                    ++raw2_count;
                }
            }
        }
        ctx_blob_head h_f16;
        h_f16.fmt          = static_cast<int32_t>(ctx_kv_fmt::resident_q8);
        h_f16.draft_kv_fmt = 1;
        h_f16.idx_fmt      = 1;
        h_f16.cells        = sp2.n_cells;
        h_f16.n            = 2048;
        h_f16.draft_n      = 2048;
        h_f16.index_n      = 2048;
        h_f16.state_bytes  = ck2;
        const bool ok_match   = ctx_blob_adopt_check(h_f16, secs2, cls2, sp2.n_cells, ctx_kv_fmt::resident_q8, ck2, err, 1, 1);
        const bool ref_draft  = !ctx_blob_adopt_check(h_f16, secs2, cls2, sp2.n_cells, ctx_kv_fmt::resident_q8, ck2, err, 0, 1);
        const bool ref_idx    = !ctx_blob_adopt_check(h_f16, secs2, cls2, sp2.n_cells, ctx_kv_fmt::resident_q8, ck2, err, 1, 0);
        check("sparse + Q8 draft + F16 summaries has 12 half-size summary buffers, 0 raw keys, and refuses fmt mismatch",
              p2 && raw2_count == 0 && sum2_count == 12 && sum2_bytes == 12LL * ctx_summary_prefix_bytes(2048, true) &&
                  ok_match && ref_draft && ref_idx,
              "sum2=" + std::to_string(sum2_bytes / 1024) + " KiB, sum2_count=" + std::to_string(sum2_count));
    }

    // 3. Pooled -np 2..8 VMM kv_pool eligibility: live_bytes >= needed passes even when live_bytes < full slot capacity
    {
        std::vector<ctx_blob_sec> secs;
        int64_t                   total = 0;
        std::string               err;
        ctx_blob_plan(secs, total, qffl_cls, sp.n_cells, ctx_rows{2048, 2048, 2048}, ck_bytes_g0, err);

        struct pool_mock {
            const std::vector<const model::buffer_class *> * cls;
            int64_t                                          max_cells;
            int64_t                                          mapped_cells;
        };
        const auto live_cb = [](int32_t cls, int32_t part, int32_t card, void * user) -> int64_t {
            const auto * pm = static_cast<const pool_mock *>(user);
            const auto & p  = (*pm->cls)[size_t(cls)]->parts[size_t(part)];
            const int64_t cap = p.bytes[card];
            if (p.name == "select depth") {
                return cap;
            }
            if (wname(p.name, "summaries")) {
                return ctx_summary_prefix_bytes(pm->mapped_cells);
            }
            return (cap / pm->max_cells) * pm->mapped_cells;
        };

        // Slot has 1 VMM page (16,384 cells) mapped out of 262,144 logical cells: live_bytes < cap, but >= n=2048 -> PASS
        pool_mock one_page{&qffl_cls, sp.n_cells, 16384};
        const bool one_page_ok = ctx_blob_check_live_bytes(secs, live_cb, &one_page, err);

        // Slot was trimmed/reclaimed (0 pages mapped) -> FAIL cleanly
        pool_mock zero_pages{&qffl_cls, sp.n_cells, 0};
        const bool zero_refused = !ctx_blob_check_live_bytes(secs, live_cb, &zero_pages, err);

        check("pooled VMM kv_pool eligibility accepts 1-page mapped slot (< max_slot_bytes) and rejects unmapped slot",
              one_page_ok && zero_refused);
    }

    // 4. Unified host_ram_budget (MemAvailable - ple_bytes - 2 GiB) & LRU eviction protecting PLE + pinned entries
    {
        constexpr int64_t GiB = int64_t(1) << 30;
        constexpr int64_t MiB = int64_t(1) << 20;
        host_ram_budget   budget;
        budget.ple_bytes           = uint64_t(20) * GiB;  // ~20 GiB Q8_0 PLE table
        budget.headroom_bytes      = 2 * GiB;
        budget.test_avail_override = 24 * GiB;  // slack = 24 - 20 - 2 = 2 GiB

        state_cache_book book;
        // User cap = 8 GiB, host slack = 2 GiB -> effective cap must clamp to 2 GiB
        const int64_t cap0 = state_cache_book::effective_budget_bytes(budget, 8 * GiB, 0);
        const bool    cap_clamped = (cap0 == 2 * GiB);

        auto make_entry = [](int32_t tag, int64_t bytes, int64_t ts) {
            auto e    = std::make_shared<state_cache_entry>();
            e->tokens.assign(1024, tag);
            e->blob.assign(size_t(bytes), 0x1u);
            e->t_last = ts;
            return e;
        };

        // Insert 2 blobs of 900 MiB each (total 1,800 MiB <= 2,048 MiB)
        int32_t ev0 = -1;
        const bool fit1 = book.make_room(budget, 8 * GiB, 900 * MiB, &ev0);
        auto e1 = make_entry(1, 900 * MiB, 100);
        book.put(e1);
        budget.test_avail_override -= 900 * MiB;  // simulate MemAvailable dropping as RAM is allocated

        const bool fit2 = book.make_room(budget, 8 * GiB, 900 * MiB, &ev0);
        auto e2 = make_entry(2, 900 * MiB, 200);
        book.put(e2);
        budget.test_avail_override -= 900 * MiB;

        // Pin e1 (oldest, ts=100) as if adopt is in flight; inserting 500 MiB must evict e2 (ts=200), keeping pinned e1!
        e1->pins = 1;
        int32_t ev_pin = 0;
        const bool fit3 = book.make_room(budget, 8 * GiB, 500 * MiB, &ev_pin);
        const bool pin_protected = fit3 && ev_pin == 1 && book.contains_tokens(e1->tokens) &&
                                   !book.contains_tokens(e2->tokens);
        e1->pins = 0;

        // Oversized blob (3 GiB > 2 GiB PLE-safe cap) must be refused gracefully so PLE stays resident
        const bool oversized_refused = !book.make_room(budget, 8 * GiB, 3 * GiB);

        check("host_ram_budget clamps to MemAvailable-PLE-2GiB, LRU-evicts unpinned entries, and refuses oversized blobs",
              cap_clamped && fit1 && fit2 && pin_protected && oversized_refused);
    }

    // 5. Eviction-only trigger behavior & deepest strict-prefix adoption
    {
        state_cache_book     book;
        std::vector<int32_t> short_tok(512, 7);
        std::vector<int32_t> long_tok(1024, 9);
        std::vector<int32_t> deeper_tok(1536, 9);
        std::vector<int32_t> followup_tok(1600, 9);

        const bool no_dump_on_release   = !book.should_dump(long_tok, /*is_eviction=*/false, false);
        const bool no_dump_short        = !book.should_dump(short_tok, /*is_eviction=*/true, false);
        const bool no_dump_other_slot   = !book.should_dump(long_tok, /*is_eviction=*/true, /*covered=*/true);
        const bool dump_on_evict        = book.should_dump(long_tok, /*is_eviction=*/true, false);

        auto e_1k   = std::make_shared<state_cache_entry>();
        e_1k->tokens = long_tok;
        e_1k->blob.assign(1024, 1);
        book.put(e_1k);
        const bool no_dump_dup = !book.should_dump(long_tok, /*is_eviction=*/true, false);

        auto e_15k    = std::make_shared<state_cache_entry>();
        e_15k->tokens = deeper_tok;
        e_15k->blob.assign(1536, 2);
        book.put(e_15k);

        // Followup of 1600 tokens adopts deepest strict prefix (1536), unless slot already holds >= 1536
        auto hit_deep = book.find_deepest_prefix(followup_tok, 0);
        auto hit_skip = book.find_deepest_prefix(followup_tok, 1536);
        // Exact-length prompt (no fresh suffix token) must not match as strict prefix
        auto hit_exact = book.find_deepest_prefix(deeper_tok, 0);
        const bool adopt_sel_ok = hit_deep && hit_deep->tokens.size() == 1536 && !hit_skip &&
                                  hit_exact && hit_exact->tokens.size() == 1024;

        check("eviction-only trigger skips idle release, <1024 tokens, and duplicates; adopt selects deepest strict prefix",
              no_dump_on_release && no_dump_short && no_dump_other_slot && dump_on_evict && no_dump_dup &&
                  adopt_sel_ok);
    }

    report += std::string("state-blob-test: ") + (failed ? "FAIL (" : "PASS (") + std::to_string(failed) +
              " failure(s))\n";
    return failed == 0;
}

}  // namespace fn::runtime
