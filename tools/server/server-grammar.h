// Per-slot GBNF grammar driver for the FNFL constrained-output implementation.
//
// Phase 1 (fnfl-constrained, 2026-12-22):
//   * Enforce only COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT and COMMON_GRAMMAR_TYPE_USER,
//     with grammar_lazy == false.
//   * COMMON_GRAMMAR_TYPE_TOOL_CALLS is deliberately left unenforced (Phase 1 keeps
//     tools/tool_choice behaviour identical to today; the post-hoc tool-call parser
//     still extracts tool calls from unconstrained generated text).
//   * For OUTPUT_FORMAT we force lazy=false even if the chat parser set it true
//     (the response_format root rule must apply from the first generated token).
//   * For USER grammar with lazy=true we refuse (clean 4xx), to avoid mixing lazy
//     triggers with the per-step mask seam.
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
// Split engine: the slot admission path refuses any grammar request before
// fnfl_set_sampling is called, because the per-step mask seam is not split-safe
// in Phase 1.

#pragma once

#include "common.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_vocab;

namespace server_grammar {

// Result of accept() and mask uploads. Particular engines and methods set
// `err` to a clean human-readable message on failure rather than throwing
// across the C ABI.
struct server_slot_grammar {
    server_slot_grammar() = default;
    server_slot_grammar(const server_slot_grammar &)            = delete;
    server_slot_grammar & operator=(const server_slot_grammar &) = delete;
    server_slot_grammar(server_slot_grammar &&)                 = default;
    server_slot_grammar & operator=(server_slot_grammar &&)      = default;
    ~server_slot_grammar();

    // Phase 1: only OUTPUT_FORMAT and USER with lazy=false are enforceable.
    // Decide before constructing the GBNF runtime so the task is refused at
    // admission (server-context.cpp) without an engine call.
    static bool is_enforceable(common_grammar_type type, bool lazy);

    // true when this slot owns a constructed llama_grammar and a mask.
    bool active() const { return grammar_ != nullptr; }
    common_grammar_type type() const { return type_; }

    // Build the per-slot GBNF runtime from task->params.sampling.grammar +
    // task->params.chat_parser_params.generation_prompt (only OUTPUT_FORMAT
    // uses generation_prompt; USER does not prefill). On failure sets `err`
    // and returns false; the caller releases the slot with a 4xx/5xx.
    bool init(const llama_vocab * vocab,
              const std::string & gbnf,
              common_grammar_type type,
              const std::string & generation_prompt,
              std::string & err);

    // Clear the constructed grammar (called on slot release/reset).
    void reset();

    // Accept one engine-returned token id. Returns false on grammar rejection
    // or wrapper exception (slot is then released by the caller).
    bool accept(llama_token tok, std::string & err);

    // Recompute the allowed-token bitset into mask_, then write its address
    // through the caller's ptr/words. Returns false on failure.
    bool recompute_mask(std::string & err);

    // Underlying bitset and word count for fnfl_set_token_mask upload.
    const uint32_t * mask_data() const { return mask_.data(); }
    int32_t          mask_words() const { return (int32_t) mask_.size(); }

private:
    common_grammar_type  type_         = COMMON_GRAMMAR_TYPE_NONE;
    struct llama_grammar * grammar_    = nullptr; // opaque from llama-grammar.h
    std::vector<uint32_t> mask_;                   // ceil(n_vocab/32) 32-bit words
    int32_t               n_vocab_used_ = 0;       // for sanity: mask size = (n_vocab+31)/32
};

} // namespace server_grammar
