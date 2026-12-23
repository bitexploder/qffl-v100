#include "server-grammar.h"

#include "common.h"
#include "llama.h"

#include <cctype>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <utility>

// Opaque llama_grammar type and exported wrappers are declared in include/llama.h
// (added by worker grammar-runtime). The build-time contract is:
//   LLAMA_API struct llama_grammar * llama_grammar_init(
//           const struct llama_vocab * vocab,
//           const char * grammar_str,
//           const char * grammar_root,
//           bool lazy,
//           const char ** trigger_patterns,
//           size_t   num_trigger_patterns,
//           const llama_token * trigger_tokens,
//           size_t   num_trigger_tokens);
//   LLAMA_API void  llama_grammar_free(struct llama_grammar * grammar);
//   LLAMA_API bool  llama_grammar_accept_token_id(struct llama_grammar *, llama_token);
//   LLAMA_API bool  llama_grammar_mask(const struct llama_grammar *, uint32_t * words, size_t n_words);
// The wrappers convert internal exceptions to nullptr / false (no ABI throw).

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
    if (grammar_ != nullptr) {
        llama_grammar_free(grammar_);
        grammar_ = nullptr;
    }
    mask_.clear();
    mask_.shrink_to_fit();
    type_         = COMMON_GRAMMAR_TYPE_NONE;
    n_vocab_used_ = 0;
}

bool server_slot_grammar::init(const llama_vocab * vocab,
                              const std::string & gbnf,
                              common_grammar_type type,
                              const std::string & generation_prompt,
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

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        err = "server grammar: invalid vocab size";
        return false;
    }
    const int32_t n_words = (n_vocab + 31) / 32;
    n_vocab_used_ = n_vocab;
    mask_.assign((size_t) n_words, 0u);
    type_ = type;

    struct llama_grammar * g = nullptr;
    try {
        // lazy=false always (Phase 1 non-lazy; is_enforceable already filtered).
        g = llama_grammar_init(vocab,
                               gbnf.c_str(),
                               "root",
                               /*lazy=*/false,
                               /*trigger_patterns=*/nullptr,
                               /*num_trigger_patterns=*/0,
                               /*trigger_tokens=*/nullptr,
                               /*num_trigger_tokens=*/0);
    } catch (const std::exception & e) {
        err = std::string("server grammar: init threw: ") + e.what();
        reset();
        return false;
    }
    if (g == nullptr) {
        err = "server grammar: llama_grammar_init returned nullptr (invalid GBNF?)";
        reset();
        return false;
    }
    grammar_ = g;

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
    try {
        // Wrapper returns false on EOG-with-non-empty-stack and on internal error; never throws.
        return llama_grammar_accept_token_id(grammar_, tok);
    } catch (const std::exception & e) {
        err = std::string("server grammar: accept threw: ") + e.what();
        return false;
    }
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
    // Wipe once: allowed bits are set, disallowed left at 0.
    std::memset(mask_.data(), 0, mask_.size() * sizeof(uint32_t));
    try {
        // Wrapper returns false on internal error; never throws.
        if (!llama_grammar_mask(grammar_, mask_.data(), mask_.size())) {
            err = "server grammar: llama_grammar_mask returned false";
            return false;
        }
    } catch (const std::exception & e) {
        err = std::string("server grammar: mask threw: ") + e.what();
        return false;
    }
    return true;
}

} // namespace server_grammar
