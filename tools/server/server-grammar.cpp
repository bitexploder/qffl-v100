#include "server-grammar.h"

#include "common.h"
#include "llama.h"

#include <cctype>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace server_grammar {

server_slot_grammar::~server_slot_grammar() {
    reset();
}

bool server_slot_grammar::is_enforceable(common_grammar_type type, bool lazy) {
    if (lazy) {
        // Phase 1: lazy grammars (with triggers) are not wired through the per-step mask seam.
        return false;
    }
    return type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT || type == COMMON_GRAMMAR_TYPE_USER;
}

void server_slot_grammar::reset() {
    grammar_.reset(); // llama_grammar_free ignores NULL
    mask_.clear();
    type_ = COMMON_GRAMMAR_TYPE_NONE;
}

bool server_slot_grammar::init(const llama_vocab * vocab,
                               const std::string & gbnf,
                               common_grammar_type type,
                               const std::string & generation_prompt,
                               int32_t mask_words,
                               std::string & err) {
    reset();

    if (vocab == nullptr) {
        err = "server grammar: no vocab";
        return false;
    }
    if (gbnf.empty()) {
        err = "server grammar: empty GBNF";
        return false;
    }
    // The mask width is the engine's contract (fnfl_token_mask_words); a
    // non-positive width or a vocab that does not fit in it is an engine-mask
    // seam regression, not a client error.
    if (mask_words <= 0) {
        err = "server grammar: engine mask width is not positive (" + std::to_string(mask_words) + ")";
        return false;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        err = "server grammar: invalid vocab size";
        return false;
    }
    if ((int64_t) n_vocab > (int64_t) mask_words * 32) {
        err = "server grammar: vocab does not fit in the engine mask width (" + std::to_string(n_vocab) +
              " tokens > " + std::to_string(mask_words) + " words * 32)";
        return false;
    }
    // Allocate the mask at exactly the engine's width; bits past the vocabulary
    // stay 0 (llama_grammar_mask writes every word and leaves the tail zero).
    mask_.assign((size_t) mask_words, 0u);
    type_ = type;

    // lazy=false always (Phase 1 non-lazy; is_enforceable already filtered).
    // The wrapper never throws across the C ABI; it returns NULL on
    // parse/validation errors (include/llama.h).
    struct llama_grammar * g = llama_grammar_init(vocab,
                                                  gbnf.c_str(),
                                                  "root",
                                                  /*lazy=*/false,
                                                  /*trigger_patterns=*/nullptr,
                                                  /*num_trigger_patterns=*/0,
                                                  /*trigger_tokens=*/nullptr,
                                                  /*num_trigger_tokens=*/0);
    if (g == nullptr) {
        err = "server grammar: llama_grammar_init returned nullptr (invalid GBNF?)";
        reset();
        return false;
    }
    grammar_.reset(g);

    // Prefill generation-prompt tokens (OUTPUT_FORMAT only). Mirrors upstream
    // common/sampling.cpp:288-303: skip a leading-space first token when the
    // prompt does not start with whitespace, because some tokenizers prepend a
    // BOS or pad token that we must not feed to the grammar.
    if (common_grammar_needs_prefill({type, gbnf}) && !generation_prompt.empty()) {
        std::vector<llama_token> tokens;
        try {
            tokens = common_tokenize(vocab, generation_prompt, /*add_special=*/false, /*parse_special=*/true);
        } catch (const std::exception & e) {
            err = std::string("server grammar: tokenize generation_prompt threw: ") + e.what();
            reset();
            return false;
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::string piece;
            try {
                piece = common_token_to_piece(vocab, tokens[i], /*special=*/true);
            } catch (const std::exception & e) {
                err = std::string("server grammar: token_to_piece threw: ") + e.what();
                reset();
                return false;
            }
            if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                !std::isspace((unsigned char) generation_prompt[0])) {
                continue;
            }
            std::string inner_err;
            if (!accept(tokens[i], inner_err)) {
                err = "server grammar: prefill token rejected (" + inner_err +
                      ") -- generation_prompt does not match grammar";
                reset();
                return false;
            }
        }
    }

    // Initial mask before the first step.
    if (!recompute_mask(err)) {
        reset();
        return false;
    }

    return true;
}

bool server_slot_grammar::accept(llama_token tok, std::string & err) {
    if (grammar_ == nullptr) {
        err = "server grammar: no grammar";
        return false;
    }
    // The wrapper never throws across the C ABI; it returns false on
    // EOG-with-non-empty-stack and on internal error (out-of-range token, dead
    // grammar).
    if (!llama_grammar_accept_token_id(grammar_.get(), tok)) {
        err = "grammar state rejected the token (wrapper returned false)";
        return false;
    }
    return true;
}

bool server_slot_grammar::recompute_mask(std::string & err) {
    if (grammar_ == nullptr) {
        err = "server grammar: no grammar";
        return false;
    }
    if (mask_.empty()) {
        err = "server grammar: empty mask (init?)";
        return false;
    }
    // No caller-side wipe: llama_grammar_mask writes all of words[0..n_words-1]
    // (include/llama.h: "All of words[0..n_words-1] is written (bits for ids
    // >= n_vocab stay 0)"), so every word is fully overwritten each call.
    // The wrapper never throws across the C ABI; it returns false on internal
    // error or a too-small buffer (the engine's width contract makes the latter
    // impossible here).
    if (!llama_grammar_mask(grammar_.get(), mask_.data(), mask_.size())) {
        err = "server grammar: llama_grammar_mask returned false";
        return false;
    }
    // An all-zero mask means the grammar allows no token at all. Uploading it
    // would be refused by the engine (fnfl_set_token_mask: "no token is
    // allowed", FNFL_BAD_REQUEST), which would misclassify an internal grammar
    // dead end as a client error; fail here with a distinguishable message.
    for (uint32_t w : mask_) {
        if (w != 0u) {
            return true;
        }
    }
    err = "server grammar: mask recompute left no allowed token (grammar dead end)";
    return false;
}

} // namespace server_grammar
