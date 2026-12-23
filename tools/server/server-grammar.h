// Per-slot grammar driver for the FNFL constrained-output implementation.
//
// Phase 1 (fnfl-constrained, 2026-12-22):
//   * Enforce only COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT and COMMON_GRAMMAR_TYPE_USER,
//     with grammar_lazy == false.
//   * COMMON_GRAMMAR_TYPE_TOOL_CALLS is deliberately left unenforced (Phase 1 keeps
//     tools/tool_choice behaviour identical to today; the post-hoc tool-call parser
//     still extracts tool calls from unconstrained generated text).
//   * A lazy OUTPUT_FORMAT or USER grammar is refused at admission (clean 4xx,
//     fnfl_refused in server-context.cpp) rather than running silently unenforced.
//     (server-common.cpp forces lazy=false for OUTPUT_FORMAT; the refusal is a
//     backstop.)
//   * Grammar combined with ignore_eos or a reasoning budget (reasoning_budget >= 0)
//     is refused at admission too: the engine refuses the combination in
//     fnfl_set_sampling (the budget's forced close writes the sampler's one forced
//     token, which the grammar mask does not gate).
//
// Lifecycle (server-side flow):
//   1. The chat parser / completion field handler (server-common.cpp,
//      server-schema.cpp) sets common_params_sampling::grammar of type
//      OUTPUT_FORMAT or USER. chat_parser_params.generation_prompt is the
//      prefill string for OUTPUT_FORMAT (Qwen3-Coder / Qwen3-Coder-like).
//   2. After the slot is admitted (start_prompt / tu_admit), the slot's
//      grammar is constructed from those fields and the vocab.
//   3. The engine's fnfl_sampling grammar flag is set true so the engine
//      produces one non-speculative token per step (engine-mask PR).
//   4. The initial allowed-token mask is uploaded before the first step.
//   5. apply_step accepts the returned token, and (if !r.end) recomputes the
//      mask and uploads it again before the next step.
//
// Mask width: the engine owns the contract. fnfl_token_mask_words()
// (fn/fnfl.h) is the single source of truth for the mask's word count, and
// fnfl_set_token_mask requires exactly that width. The driver allocates its
// mask with the width the caller passes to init() (taken from
// fnfl_token_mask_words()), so the server can never hand the engine a
// wrong-width mask; bits past the vocabulary stay 0 (llama_grammar_mask
// guarantees that).
//
// Split engine: the slot admission path refuses any grammar request before
// fnfl_set_sampling is called, because the per-step mask seam is not split-safe
// in Phase 1.

#pragma once

#include "common.h"
#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace server_grammar {

// Owns the opaque llama_grammar handle. llama_grammar_free ignores NULL, so an
// empty handle is a no-op. The driver owns it through this unique_ptr so that
// moving a server_slot_grammar transfers ownership and leaves the source empty:
// a raw llama_grammar* member would be copied by the implicit move constructor,
// giving two owners of one handle and a latent double-free (the member was a
// raw pointer until 2026-12-22; slot.grammar is built via make_unique and never
// moved, so the bug was never exercised).
struct llama_grammar_deleter {
    void operator()(struct llama_grammar * grammar) const { llama_grammar_free(grammar); }
};
using grammar_handle = std::unique_ptr<struct llama_grammar, llama_grammar_deleter>;

struct server_slot_grammar {
    server_slot_grammar() = default;
    ~server_slot_grammar();

    // Move transfers the grammar handle and the mask; the source is left empty.
    server_slot_grammar(server_slot_grammar &&)                 = default;
    server_slot_grammar & operator=(server_slot_grammar &&)      = default;
    server_slot_grammar(const server_slot_grammar &)            = delete;
    server_slot_grammar & operator=(const server_slot_grammar &) = delete;

    // Phase 1: only OUTPUT_FORMAT and USER with lazy=false are enforceable.
    // Decide before constructing the GBNF runtime so the task is refused at
    // admission (server-context.cpp) without an engine call.
    static bool is_enforceable(common_grammar_type type, bool lazy);

    // true when this slot owns a constructed llama_grammar and a mask.
    bool active() const { return grammar_ != nullptr; }
    common_grammar_type type() const { return type_; }

    // Build the per-slot GBNF runtime from task->params.sampling.grammar +
    // task->params.chat_parser_params.generation_prompt (only OUTPUT_FORMAT
    // uses generation_prompt; USER does not prefill), and allocate the
    // allowed-token mask with exactly `mask_words` words -- the engine's width
    // contract (fnfl_token_mask_words()); the caller passes it in so the driver
    // never computes the width itself. A non-positive `mask_words`, or a vocab
    // that does not fit in the width, is an engine-mask seam regression and
    // fails here. On any failure sets `err` and returns false; the caller
    // releases the slot with a 4xx/5xx.
    bool init(const llama_vocab * vocab,
              const std::string & gbnf,
              common_grammar_type type,
              const std::string & generation_prompt,
              int32_t mask_words,
              std::string & err);

    // Clear the constructed grammar and mask (called on slot release/reset).
    void reset();

    // Accept one engine-returned token id. Returns false on grammar rejection
    // (the slot is then released by the caller). Never throws: the GBNF C ABI
    // wrappers do not throw across the ABI boundary.
    bool accept(llama_token tok, std::string & err);

    // Recompute the allowed-token bitset into mask_. Returns false on failure.
    // An all-zero result (no allowed token) is treated as failure with a
    // distinguishable message: uploading it would be refused by the engine as
    // a bad request, misclassifying an internal grammar dead end as a client
    // error.
    bool recompute_mask(std::string & err);

    // Bitset and word count for fnfl_set_token_mask upload. The word count is
    // the engine's contract width passed to init().
    const uint32_t * mask_data() const { return mask_.data(); }
    int32_t          mask_words() const { return (int32_t) mask_.size(); }

private:
    common_grammar_type  type_       = COMMON_GRAMMAR_TYPE_NONE;
    grammar_handle       grammar_    = nullptr; // opaque from llama-grammar.h
    std::vector<uint32_t> mask_;                 // exactly the engine's width in words
};

} // namespace server_grammar
