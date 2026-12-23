#include "server-constrained-check.h"

#include "common.h"
#include "fn/fnfl.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "server-common.h"
#include "server-grammar.h"
#include "server-schema.h"
#include "src/llama-grammar.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void report(bool ok, const std::string & what, const std::string & detail = "") {
    std::printf("constrained-check: %s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : ": ",
                detail.c_str());
    g_fail += ok ? 0 : 1;
}

struct outcome {
    int         status = 0;
    std::string error;
    task_params params;
    bool        has_params = false;
};

outcome run_chat(const constrained_check_ctx & c, json body) {
    outcome out;
    try {
        const json parsed = oaicompat_chat_params_parse(body, c.opt);
        out.params     = server_schema::eval_llama_cmpl_schema(c.vocab, c.params_base, c.logit_bias_eog, parsed);
        out.status     = 200;
        out.has_params = true;
    } catch (...) {
        const json e = format_exception_response(std::current_exception());
        out.status   = json_value(e, "code", 500);
        out.error    = json_value(e, "message", std::string());
    }
    return out;
}

outcome run_direct(const constrained_check_ctx & c, const json & body) {
    outcome out;
    try {
        out.params     = server_schema::eval_llama_cmpl_schema(c.vocab, c.params_base, c.logit_bias_eog, body);
        out.status     = 200;
        out.has_params = true;
    } catch (...) {
        const json e = format_exception_response(std::current_exception());
        out.status   = json_value(e, "code", 500);
        out.error    = json_value(e, "message", std::string());
    }
    return out;
}

json chat_body(const json & extra = json::object()) {
    json b = { { "messages", json::array({ { { "role", "user" }, { "content", "q" } } }) } };
    for (const auto & item : extra.items()) {
        b[item.key()] = item.value();
    }
    return b;
}

json direct_body(const json & extra = json::object()) {
    json b = { { "prompt", "q" } };
    for (const auto & item : extra.items()) {
        b[item.key()] = item.value();
    }
    return b;
}

std::string describe(const outcome & o) {
    std::string s = "status " + std::to_string(o.status);
    if (!o.error.empty()) {
        s += ", error " + json(o.error).dump();
    }
    if (o.has_params) {
        const auto & p = o.params;
        s += ", budget " + std::to_string(p.sampling.reasoning_budget_tokens);
        s += ", grammar ";
        if (p.sampling.grammar.empty()) {
            s += "none";
        } else {
            s += std::string(p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT ? "output_format"
                             : p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_USER         ? "user"
                             : p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_TOOL_CALLS   ? "tool_calls"
                                                                                           : "none") +
                 (p.sampling.grammar_lazy ? "/lazy" : "/active");
        }
    }
    return s;
}

void expect_chat_ok(const constrained_check_ctx & c, const std::string & name, const json & body,
                    const std::function<bool(const task_params &)> & verify) {
    const outcome o = run_chat(c, body);
    bool          ok = o.status == 200 && o.has_params;
    if (ok) {
        try {
            ok = verify(o.params);
        } catch (const std::exception & e) {
            ok = false;
        }
    }
    report(ok, name, describe(o));
}

void expect_chat_400(const constrained_check_ctx & c, const std::string & name, const json & body,
                     const std::string & contains = "") {
    const outcome o = run_chat(c, body);
    const bool    ok = o.status == 400 && (contains.empty() || o.error.find(contains) != std::string::npos);
    report(ok, name, describe(o));
}

void expect_direct_ok(const constrained_check_ctx & c, const std::string & name, const json & body,
                      const std::function<bool(const task_params &)> & verify) {
    const outcome o = run_direct(c, body);
    bool          ok = o.status == 200 && o.has_params;
    if (ok) {
        try {
            ok = verify(o.params);
        } catch (const std::exception & e) {
            ok = false;
        }
    }
    report(ok, name, describe(o));
}

void expect_direct_400(const constrained_check_ctx & c, const std::string & name, const json & body,
                       const std::string & contains = "") {
    const outcome o = run_direct(c, body);
    const bool    ok = o.status == 400 && (contains.empty() || o.error.find(contains) != std::string::npos);
    report(ok, name, describe(o));
}

json production_schema() {
    return json::parse(R"JSON({
        "type": "object",
        "properties": {
            "language": {"type": "string"},
            "custom_fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field_name": {"type": "string", "enum": ["expense_amount"]},
                        "value": {"type": "string"}
                    },
                    "required": ["field_name", "value"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["language", "custom_fields"],
        "additionalProperties": false
    })JSON");
}

json json_schema_rf(const json & schema, const json & strict = false, const std::string & name = "document_analysis") {
    return json{
        { "type", "json_schema" },
        { "json_schema", { { "name", name }, { "strict", strict }, { "schema", schema } } },
    };
}

//
// Differential mask checks: llama_grammar_mask (the fast path) must agree bit-for-bit with the
// upstream-shaped reference llama_grammar_apply_impl over the whole vocabulary, at every grammar
// state we visit (initial, self-loop interiors, token-topped rules, mid-codepoint UTF-8 states).
//

struct mask_diff_stats {
    int         states     = 0;
    int         mismatches = 0;
    std::string first;
};

std::string hex_preview(const std::string & s) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    const size_t  n = std::min<size_t>(s.size(), 12);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    if (s.size() > n) {
        out += "..";
    }
    return out + " (" + std::to_string(s.size()) + " bytes)";
}

bool mask_state_diff(const llama_vocab * vocab, const llama_grammar * g, const std::string & label, int step,
                     mask_diff_stats & st) {
    const int32_t n_tokens = llama_vocab_n_tokens(vocab);
    const size_t  n_words  = (size_t(n_tokens) + 31) / 32;
    std::vector<uint32_t> words(n_words, 0);
    if (g == nullptr || !llama_grammar_mask(g, words.data(), words.size())) {
        st.mismatches++;
        if (st.first.empty()) {
            st.first = label + " state " + std::to_string(step) + ": llama_grammar_mask returned false";
        }
        return false;
    }

    llama_grammar * ref = llama_grammar_clone_impl(*g);
    std::vector<llama_token_data> data(static_cast<size_t>(n_tokens));
    for (int32_t t = 0; t < n_tokens; ++t) {
        data[size_t(t)] = { t, 0.0f, 0.0f };
    }
    llama_token_data_array cur = { data.data(), data.size(), -1, false };
    llama_grammar_apply_impl(*ref, &cur);
    llama_grammar_free_impl(ref);

    ++st.states;
    for (int32_t t = 0; t < n_tokens; ++t) {
        const bool mask_ok = ((words[size_t(t) >> 5] >> (t & 31)) & 1u) != 0;
        const bool ref_ok  = std::isfinite(cur.data[size_t(t)].logit);
        if (mask_ok != ref_ok) {
            ++st.mismatches;
            if (st.first.empty()) {
                const std::string piece = common_token_to_piece(vocab, t, true);
                st.first = label + " state " + std::to_string(step) + ": token " + std::to_string(t) + " piece " +
                           hex_preview(piece) + " fast=" + (mask_ok ? "1" : "0") + " ref=" + (ref_ok ? "1" : "0");
            }
        }
    }
    return true;
}

std::vector<llama_token> piece_tokens(const llama_vocab * vocab, const std::string & text) {
    return common_tokenize(vocab, text, /* add_special */ false, /* parse_special */ false);
}

bool mask_allows(const llama_grammar * g, llama_token t) {
    const int32_t         n_tokens = llama_vocab_n_tokens(g->vocab);
    const size_t          n_words  = (size_t(n_tokens) + 31) / 32;
    std::vector<uint32_t> words(n_words, 0);
    if (!llama_grammar_mask(g, words.data(), words.size())) {
        return false;
    }
    return ((words[size_t(t) >> 5] >> (t & 31)) & 1u) != 0;
}

llama_token pick_allowed_non_eog(const llama_vocab * vocab, const llama_grammar * g, int salt, bool continuation_only) {
    const int32_t         n_tokens = llama_vocab_n_tokens(vocab);
    const size_t          n_words  = (size_t(n_tokens) + 31) / 32;
    std::vector<uint32_t> words(n_words, 0);
    if (!llama_grammar_mask(g, words.data(), words.size())) {
        return -1;
    }
    std::vector<llama_token> candidates;
    for (int32_t t = 0; t < n_tokens; ++t) {
        if (llama_vocab_is_eog(vocab, t)) {
            continue;
        }
        if (((words[size_t(t) >> 5] >> (t & 31)) & 1u) == 0) {
            continue;
        }
        const std::string piece = common_token_to_piece(vocab, t, true);
        if (piece.empty() || piece[0] == 0) {
            continue;
        }
        if (continuation_only) {
            const unsigned char b = static_cast<unsigned char>(piece[0]);
            if ((b & 0xC0) == 0x80) {
                candidates.push_back(t);
            }
        } else if (piece.size() <= 8) {
            bool printable = true;
            for (char ch : piece) {
                const unsigned char b = static_cast<unsigned char>(ch);
                if (b < 0x20 || b > 0x7e) {
                    printable = false;
                    break;
                }
            }
            if (printable) {
                candidates.push_back(t);
            }
        }
        if (candidates.size() >= 512) {
            break;
        }
    }
    if (candidates.empty()) {
        return -1;
    }
    return candidates[size_t((salt < 0 ? -salt : salt) % int(candidates.size()))];
}

bool feed_tokens_checked(const llama_vocab * vocab, llama_grammar * g, const std::string & label, int & step,
                         const std::vector<llama_token> & toks, bool require_allowed, mask_diff_stats & st) {
    for (llama_token t : toks) {
        if (require_allowed && !mask_allows(g, t)) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = label + " state " + std::to_string(step) + ": expected-valid token " +
                           std::to_string(t) + " piece " + hex_preview(common_token_to_piece(vocab, t, true)) +
                           " not allowed by mask";
            }
            return false;
        }
        if (!llama_grammar_accept_token_id(g, t)) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = label + " state " + std::to_string(step) + ": llama_grammar_accept_token_id rejected " +
                           std::to_string(t);
            }
            return false;
        }
        ++step;
        mask_state_diff(vocab, g, label, step, st);
    }
    return true;
}

void auto_walk_checked(const llama_vocab * vocab, llama_grammar * g, const std::string & label, int & step, int max_steps,
                       mask_diff_stats & st, int salt = 0) {
    for (int i = 0; i < max_steps; ++i) {
        const llama_token t = pick_allowed_non_eog(vocab, g, salt + step * 7919 + i * 37, false);
        if (t < 0) {
            break;
        }
        if (!llama_grammar_accept_token_id(g, t)) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = label + " state " + std::to_string(step) + ": mask-allowed token " + std::to_string(t) +
                           " was rejected by accept";
            }
            return;
        }
        ++step;
        mask_state_diff(vocab, g, label, step, st);
    }
}

int differential_mask_checks(const constrained_check_ctx & c) {
    const int            start = g_fail;
    const llama_vocab *  vocab = c.vocab;
    const int32_t        n_tokens = llama_vocab_n_tokens(vocab);
    mask_diff_stats      st;

    const auto one_case = [&](const std::string & label, const std::string & gbnf,
                              const std::vector<std::string> & feeds, int auto_steps, int salt) {
        llama_grammar * g = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (g == nullptr) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = label + ": grammar failed to init";
            }
            return;
        }
        int step = 0;
        mask_state_diff(vocab, g, label, step, st);
        for (const std::string & text : feeds) {
            const std::vector<llama_token> toks = piece_tokens(vocab, text);
            if (!feed_tokens_checked(vocab, g, label, step, toks, true, st)) {
                llama_grammar_free(g);
                return;
            }
        }
        if (auto_steps > 0) {
            auto_walk_checked(vocab, g, label, step, auto_steps, st, salt);
        }
        llama_grammar_free(g);
    };

    // GBNF corpus: alternatives/repetition, char-NOT self loops ([^"\\], [^<]), CHAR_ANY self loop,
    // nullable prefix, and direct literal matches
    one_case("diff gbnf alternatives", R"(root ::= ("ab" | "a" | [a-c]{1,3}) "!")", { "ab!" }, 6, 1);
    one_case("diff gbnf char-not quote", R"(root ::= "\"" [^"\\]* "\"")", { "\"hello world\"" }, 8, 2);
    one_case("diff gbnf char-not lt", R"(root ::= [^<]* "<" "end")", { "abc<end" }, 8, 3);
    one_case("diff gbnf char-any loop", R"(root ::= .* "Z")", { "abcdZ" }, 8, 4);
    one_case("diff gbnf nullable prefix", R"(root ::= "a"? "b"* "c")", { "abbbc" }, 6, 5);
    one_case("diff gbnf range unicode", "root ::= [\\x80-\\U0010FFFF]* \"!\"" , { "\xC3\xA9\xE4\xB8\xAD!" }, 6, 6);
    // an empty stack (a finished alternative) alongside an unfinished one: EOG is allowed AND the
    // unfinished branch must keep its tokens
    one_case("diff gbnf completed alt", R"(root ::= "a" | "ab")", { "a" }, 2, 7);
    one_case("diff gbnf completed repeated alt", R"(root ::= ("a" | "aa")* "!")", { "aa" }, 3, 8);

    // token-topped rule: <[id]> binds the rule to specific vocabulary token ids
    const std::vector<llama_token> yes_toks = piece_tokens(vocab, "yes");
    const std::vector<llama_token> no_toks  = piece_tokens(vocab, "no");
    if (!yes_toks.empty() && !no_toks.empty()) {
        const llama_token y0 = yes_toks[0];
        const llama_token n0 = no_toks[0];
        const std::string gbnf = "root ::= <[" + std::to_string(y0) + "]> \"!\" | <[" + std::to_string(n0) + "]> \"?\"";
        llama_grammar * g = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (g == nullptr) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = "diff token-topped: grammar failed to init";
            }
        } else {
            int step = 0;
            mask_state_diff(vocab, g, "diff token-topped", step, st);
            feed_tokens_checked(vocab, g, "diff token-topped yes", step, { y0 }, true, st);
            feed_tokens_checked(vocab, g, "diff token-topped yes !", step, piece_tokens(vocab, "!"), true, st);
            llama_grammar_free(g);
        }
        const std::string gbnf_not = "root ::= !<[" + std::to_string(y0) + "]> \"a\"";
        llama_grammar * g2 = llama_grammar_init(vocab, gbnf_not.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (g2 == nullptr) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = "diff token-not: grammar failed to init";
            }
        } else {
            int step = 0;
            mask_state_diff(vocab, g2, "diff token-not", step, st);
            feed_tokens_checked(vocab, g2, "diff token-not a", step, piece_tokens(vocab, "a"), true, st);
            llama_grammar_free(g2);
        }
    }

    // Mixed char rule + token-ID rule: a multi-character token must not satisfy a literal prefix
    // and then match the token-ID rule on its leftover characters. The mask (reference and fast)
    // and accept must all reject it.
    {
        llama_token multi = -1;
        for (int32_t t = 0; t < n_tokens; ++t) {
            if (llama_vocab_is_eog(vocab, t)) {
                continue;
            }
            const std::string piece = common_token_to_piece(vocab, t, true);
            if (piece.size() < 2) {
                continue;
            }
            const unsigned char c0 = static_cast<unsigned char>(piece[0]);
            if (!std::isalnum(c0)) {
                continue;
            }
            bool ascii = true;
            for (unsigned char ch : piece) {
                if (ch < 0x21 || ch > 0x7e) {
                    ascii = false;
                    break;
                }
            }
            if (ascii) {
                multi = t;
                break;
            }
        }
        report(multi >= 0, "diff mixed char/token: found a multi-character vocabulary token");
        if (multi >= 0) {
            const std::string piece = common_token_to_piece(vocab, multi, true);
            const char        first = piece[0];
            const std::string gbnf  = std::string("root ::= \"") + (first == '"' || first == '\\' ? std::string("\\") : std::string()) +
                                      first + "\" <[" + std::to_string(multi) + "]>";
            llama_grammar * g = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
            if (g == nullptr) {
                ++st.mismatches;
                if (st.first.empty()) {
                    st.first = "diff mixed char/token: grammar failed to init";
                }
                report(false, "diff mixed char/token: grammar initializes");
            } else {
                int step = 0;
                mask_state_diff(vocab, g, "diff mixed char/token", step, st);
                const bool mask_allowed = mask_allows(g, multi);
                llama_grammar_free(g);
                llama_grammar * g2 = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
                const bool accepted = g2 != nullptr && llama_grammar_accept_token_id(g2, multi);
                llama_grammar_free(g2);
                report(!mask_allowed && !accepted,
                       "diff mixed char/token: leftover characters after a char rule reject the token in mask and accept",
                       "mask_allowed " + std::to_string(mask_allowed) + ", accepted " + std::to_string(accepted));
            }
        }
    }

    // UTF-8 split tokens: enter a mid-codepoint grammar state and compare masks there
    {
        llama_token lead_tok = -1;
        llama_token cont_tok = -1;
        for (int32_t t = 0; t < n_tokens && (lead_tok < 0 || cont_tok < 0); ++t) {
            if (llama_vocab_is_eog(vocab, t)) {
                continue;
            }
            const std::string piece = common_token_to_piece(vocab, t, true);
            if (piece.empty()) {
                continue;
            }
            const unsigned char b0 = static_cast<unsigned char>(piece[0]);
            if (lead_tok < 0 && piece.size() <= 2 && b0 >= 0xC2 && b0 <= 0xF4) {
                // a token ending in an incomplete UTF-8 sequence: check the last byte is a lead byte
                const unsigned char b_last = static_cast<unsigned char>(piece.back());
                if (b_last >= 0xC2 && b_last <= 0xF4) {
                    lead_tok = t;
                }
            }
            if (cont_tok < 0 && piece.size() == 1 && (b0 & 0xC0) == 0x80) {
                cont_tok = t;
            }
        }
        if (cont_tok >= 0) {
            // Even an exact token-ID match cannot start a UTF-8 sequence with a continuation byte.
            const std::string gbnf = "root ::= <[" + std::to_string(cont_tok) + "]>";
            llama_grammar * gt = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
            report(gt && !mask_allows(gt, cont_tok) && !llama_grammar_accept_token_id(gt, cont_tok),
                   "diff token-id invalid utf8: mask and accept reject a lone continuation byte");
            llama_grammar_free(gt);
        }
        if (lead_tok >= 0) {
            // A token-ID rule at the token boundary accepts a token whose piece is only an
            // incomplete UTF-8 lead byte (a valid prefix);
            // the reference mask and the trie walk must agree.
            const std::string gbnf = "root ::= <[" + std::to_string(lead_tok) + "]> \"z\"";
            llama_grammar * gt = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
            if (gt == nullptr) {
                ++st.mismatches;
                if (st.first.empty()) {
                    st.first = "diff token-id partial utf8: grammar failed to init";
                }
            } else {
                int step = 0;
                mask_state_diff(vocab, gt, "diff token-id partial utf8", step, st);
                const bool mask_allowed = mask_allows(gt, lead_tok);
                llama_grammar_free(gt);
                llama_grammar * gt2 = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
                const bool accepted = gt2 != nullptr && llama_grammar_accept_token_id(gt2, lead_tok);
                llama_grammar_free(gt2);
                report(mask_allowed && accepted,
                       "diff token-id partial utf8: mask and accept both allow a matching token-id lead-byte token",
                       "mask_allowed " + std::to_string(mask_allowed) + ", accepted " + std::to_string(accepted));
            }
        }
        llama_grammar * g = llama_grammar_init(vocab, R"(root ::= "\"" [^"]* "\"")", "root", false, nullptr, 0,
                                               nullptr, 0);
        if (g != nullptr) {
            int step = 0;
            mask_state_diff(vocab, g, "diff utf8 split", step, st);
            if (lead_tok >= 0 && cont_tok >= 0) {
                feed_tokens_checked(vocab, g, "diff utf8 split quote", step, piece_tokens(vocab, "\""), true, st);
                const bool lead_ok = feed_tokens_checked(vocab, g, "diff utf8 split lead", step, { lead_tok }, true, st);
                const bool mid_state = lead_ok && g->partial_utf8.n_remain > 0;
                int guard = 0;
                while (lead_ok && g->partial_utf8.n_remain > 0 && guard++ < 6) {
                    const llama_token ct = pick_allowed_non_eog(vocab, g, guard, true);
                    const llama_token use = ct >= 0 ? ct : cont_tok;
                    if (!feed_tokens_checked(vocab, g, "diff utf8 split continuation", step, { use }, true, st)) {
                        break;
                    }
                }
                if (!mid_state) {
                    ++st.mismatches;
                    if (st.first.empty()) {
                        st.first = "diff utf8 split: expected a mid-codepoint state after token " +
                                   std::to_string(lead_tok) + " piece " +
                                   hex_preview(common_token_to_piece(vocab, lead_tok, true));
                    }
                }
                if (g->partial_utf8.n_remain == 0) {
                    feed_tokens_checked(vocab, g, "diff utf8 split close", step, piece_tokens(vocab, "\""), true, st);
                }
            } else {
                // no byte-level split tokens in this vocabulary: still compare the regular states
                feed_tokens_checked(vocab, g, "diff utf8 text", step, piece_tokens(vocab, "\"\xC3\xA9\""), true, st);
            }
            llama_grammar_free(g);
        } else {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = "diff utf8 split: grammar failed to init";
            }
        }
    }

    // JSON grammar from the production schema, driven along a valid document path
    {
        const std::string gbnf = json_schema_to_grammar_strict(production_schema());
        llama_grammar * g = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (g == nullptr) {
            ++st.mismatches;
            if (st.first.empty()) {
                st.first = "diff json schema: grammar failed to init";
            }
        } else {
            int step = 0;
            mask_state_diff(vocab, g, "diff json schema", step, st);
            const std::string doc =
                "{\"language\":\"english\",\"custom_fields\":[{\"field_name\":\"expense_amount\",\"value\":\"USD "
                "12.34\"}]}";
            if (!feed_tokens_checked(vocab, g, "diff json schema doc", step, piece_tokens(vocab, doc), true, st)) {
                // keep the differential stats from the states already visited
            }
            llama_grammar_free(g);
        }
    }

    report(st.mismatches == 0, "grammar runtime: fast mask matches llama_grammar_apply_impl over the whole vocab",
           "states " + std::to_string(st.states) + ", mismatches " + std::to_string(st.mismatches) +
               (st.first.empty() ? "" : ", first " + st.first));
    return g_fail - start;
}

int grammar_runtime_checks(const constrained_check_ctx & c) {
    const llama_vocab * vocab = c.vocab;
    const int           start = g_fail;

    const auto init = [&](const std::string & gbnf) {
        return llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
    };
    const auto bit_set = [](const std::vector<uint32_t> & words, llama_token t) {
        return ((words[(size_t) t >> 5] >> (t & 31)) & 1u) != 0;
    };

    // malformed / resource-exhausting grammars are rejected as nullptr
    const char * const malformed[] = {
        "root ::= \"a\"{3,2}",
        "root ::= \"a\"{2001}",
        "root ::= \"a\"{1,2001}",
        "root ::= \"a\"{0,2001}",
        "root ::= \"unterminated",
    };
    for (const char * g : malformed) {
        llama_grammar * h = init(g);
        report(h == nullptr, std::string("grammar runtime: rejects malformed/over-bound ") + g);
        llama_grammar_free(h);
    }
    {
        llama_grammar * h = init("root ::= \"a\"{2,2000}");
        report(h != nullptr, "grammar runtime: accepts a bounded finite repetition {2,2000}");
        llama_grammar_free(h);
    }
    {
        std::string deep = "root ::= ";
        for (int i = 0; i < 65; ++i) {
            deep += "(";
        }
        deep += "\"a\"";
        for (int i = 0; i < 65; ++i) {
            deep += ")";
        }
        llama_grammar * h = init(deep);
        report(h == nullptr, "grammar runtime: rejects grouping nested 65 deep (max 64)");
        llama_grammar_free(h);
    }
    {
        std::string many = "root ::= ";
        for (int i = 0; i < 9; ++i) {
            many += "\"a\"{0,2000} ";
        }
        llama_grammar * h = init(many);
        report(h == nullptr, "grammar runtime: rejects expansion beyond MAX_GRAMMAR_RULES (9 x {0,2000})");
        llama_grammar_free(h);
    }
    {
        // K chained nullable pairs expand to 2^K stacks in advance_stack; the cap must reject it
        // quickly instead of stalling the inference loop.
        std::string exp = "root ::= r0 \"z\"\n";
        for (int i = 0; i < 24; ++i) {
            exp += "r" + std::to_string(i) + " ::= r" + std::to_string(i + 1) + " r" + std::to_string(i + 1) + "\n";
        }
        exp += "r24 ::= \"a\"?\n";
        llama_grammar * h = init(exp);
        report(h == nullptr, "grammar runtime: rejects exponential nullable stack expansion (K=24)");
        llama_grammar_free(h);
        llama_grammar * ok = init("root ::= \"ok\"");
        report(ok != nullptr, "grammar runtime: ordinary grammar still initializes after stack-cap rejection");
        llama_grammar_free(ok);
    }
    {
        // total element cap across all rules, and the per-symbol cap on plain rule references
        std::string many_rules = "root ::= r0\n";
        for (int i = 0; i < 80; ++i) {
            many_rules += "r" + std::to_string(i) + " ::= \"" + std::string(1800, 'a') + "\"\n";
        }
        llama_grammar * h = init(many_rules);
        report(h == nullptr, "grammar runtime: rejects total elements across rules beyond MAX_GRAMMAR_ELEMENTS");
        llama_grammar_free(h);
        std::string many_refs = "root ::= ";
        for (int i = 0; i < 140000; ++i) {
            many_refs += "A ";
        }
        many_refs += "\nA ::= \"a\"\n";
        h = init(many_refs);
        report(h == nullptr, "grammar runtime: rejects a rule with too many plain rule-reference elements");
        llama_grammar_free(h);
    }
    {
        // A chain just under the stack cap (K=11) must initialize and accept tokens promptly:
        // no quadratic set rebuild per stack/handoff call.
        std::string exp = "root ::= r0 \"z\"\n";
        for (int i = 0; i < 11; ++i) {
            exp += "r" + std::to_string(i) + " ::= r" + std::to_string(i + 1) + " r" + std::to_string(i + 1) + "\n";
        }
        for (const std::string leaf : { "\"a\"?", "\"\" | \"a\"" }) {
            const auto t0 = std::chrono::steady_clock::now();
            llama_grammar * h = init(exp + "r11 ::= " + leaf + "\n");
            int accepted = 0;
            int masks = 0;
            if (h != nullptr) {
                const auto atoks = common_tokenize(vocab, "a", false, false);
                while (atoks.size() == 1 && mask_allows(h, atoks[0])) {
                    ++masks;
                    if (accepted == 4 || !llama_grammar_accept_token_id(h, atoks[0])) {
                        break;
                    }
                    ++accepted;
                }
            }
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            report(h != nullptr && accepted == 4 && masks == 5 && ms < 2000,
                   "grammar runtime: K=11 stack chain initializes, masks and accepts tokens within 2s",
                   "r11 ::= " + leaf + ", accepted " + std::to_string(accepted) +
                       ", masks " + std::to_string(masks) + ", ms " + std::to_string(ms));
            llama_grammar_free(h);
        }

        // Each branch fits the closure cap independently, but their intermediate states
        // together exceed it. The mask and accept must use the same per-branch limit.
        exp += "r11 ::= \"a\"?\n";
        exp.replace(0, exp.find('\n'), "root ::= \"x\" r0 \"z\" | \"x\" r0 \"y\"");
        llama_grammar * h = init(exp);
        const auto x = common_tokenize(vocab, "x", false, false);
        report(h && x.size() == 1 && mask_allows(h, x[0]) && llama_grammar_accept_token_id(h, x[0]),
               "grammar runtime: K=11 two-branch mask and accept both allow x");
        llama_grammar_free(h);

        // Five individually bounded closures produce more than 8192 distinct terminal stacks.
        std::string root = "root ::= ";
        if (x.size() == 1) {
            for (char suffix = 'b'; suffix <= 'f'; ++suffix) {
                if (suffix != 'b') {
                    root += " | ";
                }
                root += "<[" + std::to_string(x[0]) + "]> r0 \"" + suffix + "\"";
            }
        }
        exp.replace(0, exp.find('\n'), root);
        h = x.size() == 1 ? init(exp) : nullptr;
        report(h && mask_allows(h, x[0]) && llama_grammar_accept_token_id(h, x[0]),
               "grammar runtime: K=11 five token-ID branches mask and accept both allow x");
        llama_grammar_free(h);

        std::vector<uint32_t> words((size_t(llama_vocab_n_tokens(vocab)) + 31) / 32);
        if (x.size() == 1) {
            for (char suffix = 'g'; suffix <= 'k'; ++suffix) {
                root += " | <[" + std::to_string(x[0]) + "]> r0 \"" + suffix + "\"";
            }
            exp.replace(0, exp.find('\n'), root);
        }
        const auto token_start = std::chrono::steady_clock::now();
        h = x.size() == 1 ? init(exp) : nullptr;
        const bool masked = h && llama_grammar_mask(h, words.data(), words.size()) && !bit_set(words, x[0]);
        const bool rejected = h && !llama_grammar_accept_token_id(h, x[0]);
        const auto token_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - token_start).count();
        report(masked && rejected && token_ms < 2000,
               "grammar runtime: K=11 ten token-ID branches mask and accept both reject x within 2s",
               "masked " + std::to_string(masked) + ", rejected " + std::to_string(rejected) +
                   ", ms " + std::to_string(token_ms));
        llama_grammar_free(h);

        // Each branch fits the per-call limit, but the combined expansion must stop early.
        root = "root ::= \"x\" r0 \"b\"";
        for (int i = 1; i < 1000; ++i) {
            root += " | \"x\" r0 \"b\"";
        }
        exp.replace(0, exp.find('\n'), root);
        const auto t0 = std::chrono::steady_clock::now();
        h = init(exp);
        const bool mask_failed = h && !llama_grammar_mask(h, words.data(), words.size());
        const bool accept_failed = h && x.size() == 1 && !llama_grammar_accept_token_id(h, x[0]);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        report(mask_failed && accept_failed && ms < 2000,
               "grammar runtime: K=11 1000 branches hit batch limit cleanly within 2s",
               "mask failed " + std::to_string(mask_failed) + ", accept failed " + std::to_string(accept_failed) +
                   ", ms " + std::to_string(ms));
        llama_grammar_free(h);

        // Each named ID selects a different small branch plus the same expensive TOKEN_NOT
        // closure. No individual batch exceeds its cap, but the sweep as a whole must stop.
        root = "root ::= ";
        for (int id = 1; id <= 1000; ++id) {
            root += "<[" + std::to_string(id) + "]> \"a\" | ";
        }
        root += "!<[1]> r0 \"z\"";
        exp.replace(0, exp.find('\n'), root);
        const auto sweep_start = std::chrono::steady_clock::now();
        h = init(exp);
        const bool sweep_failed = h && !llama_grammar_mask(h, words.data(), words.size());
        const auto sweep_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - sweep_start).count();
        report(sweep_failed && sweep_ms < 2000,
               "grammar runtime: K=11 1000 named IDs hit cumulative token sweep limit within 2s",
               "init " + std::to_string(h != nullptr) + ", mask failed " + std::to_string(sweep_failed) +
                   ", ms " + std::to_string(sweep_ms));
        llama_grammar_free(h);

        // Singleton expansions alone fit the budget, but scanning all tops per ID does not.
        root = "root ::= ";
        for (int id = 1; id <= 30000; ++id) {
            if (id > 1) {
                root += " | ";
            }
            root += "<[" + std::to_string(id) + "]> \"a\"";
        }
        exp.replace(0, exp.find('\n'), root);
        const auto scan_start = std::chrono::steady_clock::now();
        h = init(exp);
        const bool scan_failed = h && !llama_grammar_mask(h, words.data(), words.size());
        const auto scan_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - scan_start).count();
        report(scan_failed && scan_ms < 2000,
               "grammar runtime: K=11 30000 named IDs hit cumulative token sweep limit within 2s",
               "init " + std::to_string(h != nullptr) + ", mask failed " + std::to_string(scan_failed) +
                   ", ms " + std::to_string(scan_ms));
        llama_grammar_free(h);
    }
    {
        // left recursion reachable only through nullable prefixes: B -> D (nullable) and C -> A
        const char * gbnf = "root ::= A\n"
                            "A ::= B C\n"
                            "B ::= D\n"
                            "D ::= \"x\" | \"\"\n"
                            "C ::= A \"y\"\n";
        llama_grammar * h = init(gbnf);
        report(h == nullptr, "grammar runtime: rejects left recursion through a transitive-nullable prefix");
        llama_grammar_free(h);
    }
    {
        const char * gbnf = "root ::= A \"z\"\n"
                            "A ::= B C\n"
                            "B ::= \"x\" | \"\"\n"
                            "C ::= \"y\" | \"\"\n";
        llama_grammar * h = init(gbnf);
        report(h != nullptr, "grammar runtime: accepts a transitive-nullable non-recursive grammar");
        llama_grammar_free(h);
    }

    // mask contract: exact bit meanings, deterministic recompute, EOG only at completion, zero tail
    const auto token_ids = [&](const std::string & text) {
        return common_tokenize(vocab, text, /* add_special */ false, /* parse_special */ false);
    };
    const int32_t n_tokens = llama_vocab_n_tokens(vocab);
    const size_t  n_words  = (size_t(n_tokens) + 31) / 32;
    std::vector<llama_token> eogs;
    for (llama_token t = 0; t < n_tokens; ++t) {
        if (llama_vocab_is_eog(vocab, t)) {
            eogs.push_back(t);
        }
    }
    const std::vector<llama_token> yes = token_ids("yes");
    const std::vector<llama_token> no  = token_ids("no");

    {
        llama_grammar * g = init("root ::= \"yes\" | \"no\"");
        bool ok = g != nullptr;
        std::string detail;
        if (ok) {
            std::vector<uint32_t> mask(n_words, 0);
            std::vector<uint32_t> mask2(n_words, 0);
            ok = llama_grammar_mask(g, mask.data(), mask.size()) && llama_grammar_mask(g, mask2.data(), mask2.size());
            ok = ok && mask == mask2;
            ok = ok && !yes.empty() && !no.empty() && bit_set(mask, yes[0]) && bit_set(mask, no[0]);
            bool no_eog = true;
            for (llama_token t : eogs) {
                no_eog = no_eog && !bit_set(mask, t);
            }
            ok = ok && no_eog;

            std::vector<uint32_t> tail(n_words + 3, 0xFFFFFFFFu);
            const bool tail_ok = llama_grammar_mask(g, tail.data(), tail.size());
            bool zero_tail = tail_ok;
            for (size_t i = n_words; i < tail.size(); ++i) {
                zero_tail = zero_tail && tail[i] == 0;
            }
            for (int32_t t = n_tokens; t < int32_t(n_words * 32); ++t) {
                zero_tail = zero_tail && (((tail[(size_t) t >> 5] >> (t & 31)) & 1u) == 0);
            }
            ok = ok && zero_tail;

            std::vector<uint32_t> too_small(n_words > 0 ? n_words - 1 : 0, 0);
            const bool small_ok = !llama_grammar_mask(g, too_small.data(), too_small.size());
            ok = ok && small_ok;

            for (llama_token t : yes) {
                ok = ok && llama_grammar_accept_token_id(g, t);
            }
            std::vector<uint32_t> done_mask(n_words, 0);
            ok = ok && llama_grammar_mask(g, done_mask.data(), done_mask.size());
            bool eog_ok = !eogs.empty();
            for (llama_token t : eogs) {
                eog_ok = eog_ok && bit_set(done_mask, t);
            }
            ok = ok && eog_ok;
            detail = std::string("yes tokens ") + std::to_string(yes.size()) + ", no tokens " +
                     std::to_string(no.size()) + (small_ok ? "" : " (too-small buffer accepted)") +
                     (zero_tail ? "" : " (tail not zero)");
        }
        report(ok, "grammar runtime: mask allows valid starts, rejects EOG early, zeroes tail, accepts a valid token path",
               detail);
        llama_grammar_free(g);
    }
    {
        llama_grammar * g = init("root ::= \"yes\"");
        bool ok = g != nullptr && !yes.empty() && !no.empty();
        if (ok) {
            std::vector<uint32_t> mask(n_words, 0);
            ok = llama_grammar_mask(g, mask.data(), mask.size()) && bit_set(mask, yes[0]) && !bit_set(mask, no[0]);
            ok = ok && !llama_grammar_accept_token_id(g, no[0]);
        }
        report(ok, "grammar runtime: rejects a token outside the grammar");
        llama_grammar_free(g);
    }

    // strict JSON schema conversion always yields GBNF accepted by the runtime
    {
        bool ok = false;
        std::string detail;
        try {
            const std::string gbnf = json_schema_to_grammar_strict(production_schema());
            llama_grammar * h = llama_grammar_init(vocab, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
            ok = h != nullptr && gbnf.find("root ::=") != std::string::npos &&
                 gbnf.find("%llguidance") == std::string::npos;
            llama_grammar_free(h);
            detail = "gbnf " + std::to_string(gbnf.size()) + " bytes";
        } catch (const std::exception & e) {
            detail = std::string("threw: ") + e.what();
        }
        report(ok, "grammar runtime: production schema converts to GBNF and parses", detail);
    }
    {
        const json bad = json::parse(R"({"type":"string","pattern":"x"})");
        bool threw = false;
        std::string err;
        try {
            (void) json_schema_to_grammar_strict(bad);
        } catch (const std::invalid_argument & e) {
            threw = true;
            err = e.what();
        } catch (const std::exception & e) {
            err = e.what();
        }
        report(threw, "grammar runtime: strict schema conversion rejects an unconvertible pattern", err);
    }

    // server_slot_grammar lifecycle with the engine's mask width
    {
        const int32_t mask_words = fnfl_token_mask_words();
        server_grammar::server_slot_grammar sg;
        std::string err;
        const bool init_ok = sg.init(vocab, "root ::= \"yes\"", COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, "", mask_words, err);
        bool ok = init_ok && sg.active() && sg.mask_words() == mask_words && sg.type() == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT;
        if (ok) {
            for (llama_token t : yes) {
                ok = ok && sg.accept(t, err);
            }
            ok = ok && sg.recompute_mask(err);
        }
        report(ok, "grammar runtime: server_slot_grammar initializes at the engine width, accepts yes tokens, recomputes",
               ok ? "" : err);
        sg.reset();
        report(!sg.active() && sg.mask_words() == 0, "grammar runtime: server_slot_grammar reset clears state");

        std::string err2;
        server_grammar::server_slot_grammar bad;
        const bool bad_init = bad.init(vocab, "this is not valid gbnf", COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, "",
                                       mask_words, err2);
        report(!bad_init && !bad.active(), "grammar runtime: server_slot_grammar rejects invalid GBNF", err2);

        std::string err3;
        server_grammar::server_slot_grammar narrow;
        const bool narrow_init = narrow.init(vocab, "root ::= \"yes\"", COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, "",
                                             mask_words > 0 ? mask_words - 1 : 0, err3);
        report(!narrow_init && !narrow.active(),
               "grammar runtime: server_slot_grammar rejects a mask width narrower than the vocab", err3);
    }

    return g_fail - start;
}

int admission_checks(const constrained_check_ctx & c) {
    const int before = g_fail;
    const json schema = production_schema();

    // response_format envelope validation
    expect_chat_400(c, "admission: response_format without type is rejected",
                    chat_body({ { "response_format", json::object() } }), "type");
    expect_chat_400(c, "admission: response_format non-string type is rejected",
                    chat_body({ { "response_format", { { "type", 7 } } } }), "type");
    expect_chat_400(c, "admission: response_format unknown type is rejected",
                    chat_body({ { "response_format", { { "type", "yaml" } } } }), "response_format type");
    expect_chat_ok(c, "admission: response_format type text alone is allowed",
                   chat_body({ { "response_format", { { "type", "text" } } } }),
                   [](const task_params & p) { return p.sampling.grammar.empty(); });
    expect_chat_400(c, "admission: response_format text conflicts with body json_schema",
                    chat_body({ { "response_format", { { "type", "text" } } }, { "json_schema", schema } }),
                    "Cannot combine");
    expect_chat_400(c, "admission: response_format text conflicts with body grammar",
                    chat_body({ { "response_format", { { "type", "text" } } }, { "grammar", "root ::= \"x\"" } }),
                    "Cannot combine");

    expect_chat_ok(c, "admission: response_format json_object is accepted as output_format, non-lazy, inherited budget disabled",
                   chat_body({ { "response_format", { { "type", "json_object" } } } }),
                   [](const task_params & p) {
                       return !p.sampling.grammar.empty() &&
                              p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                              !p.sampling.grammar_lazy && p.sampling.reasoning_budget_tokens == -1;
                   });
    expect_chat_400(c, "admission: json_object rejects a nested schema",
                    chat_body({ { "response_format",
                                  { { "type", "json_object" }, { "schema", { { "type", "object" } } } } } }),
                    "json_object");
    expect_chat_400(c, "admission: json_object rejects a nested json_schema",
                    chat_body({ { "response_format",
                                  { { "type", "json_object" }, { "json_schema", json_schema_rf(schema) } } } }),
                    "json_object");

    expect_chat_ok(c, "admission: json_schema strict false is accepted",
                   chat_body({ { "response_format", json_schema_rf(schema, false) } }),
                   [](const task_params & p) {
                       return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                              !p.sampling.grammar_lazy && p.sampling.reasoning_budget_tokens == -1;
                   });
    expect_chat_ok(c, "admission: json_schema strict true accepts a strict-compliant schema",
                   chat_body({ { "response_format", json_schema_rf(schema, true) } }),
                   [](const task_params & p) {
                       return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                              p.sampling.reasoning_budget_tokens == -1;
                   });
    {
        const json non_strict_obj = json::parse(R"({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"]
        })");
        expect_chat_400(c, "admission: strict true rejects an object without additionalProperties:false",
                        chat_body({ { "response_format", json_schema_rf(non_strict_obj, true) } }),
                        "additionalProperties");
        const json missing_required = json::parse(R"({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": false
        })");
        expect_chat_400(c, "admission: strict true rejects a property missing from required",
                        chat_body({ { "response_format", json_schema_rf(missing_required, true) } }),
                        "required");
        const json unsupported = json::parse(R"({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": false,
            "patternProperties": {"^x": {"type": "string"}}
        })");
        expect_chat_400(c, "admission: strict true rejects unsupported strict constraints",
                        chat_body({ { "response_format", json_schema_rf(unsupported, true) } }),
                        "not supported in strict mode");
    }
    expect_chat_400(c, "admission: json_schema wrapper requires a name",
                    chat_body({ { "response_format",
                                  { { "type", "json_schema" },
                                    { "json_schema", { { "strict", false }, { "schema", schema } } } } } }),
                    "name");
    {
        json rf = json_schema_rf(schema);
        rf["json_schema"]["name"] = 7;
        expect_chat_400(c, "admission: json_schema wrapper rejects a non-string name",
                        chat_body({ { "response_format", rf } }), "name");
    }
    {
        json rf = json_schema_rf(schema);
        rf["json_schema"]["strict"] = "true";
        expect_chat_400(c, "admission: json_schema wrapper rejects a non-boolean strict",
                        chat_body({ { "response_format", rf } }), "strict");
    }
    {
        json rf = json_schema_rf(schema);
        rf["json_schema"]["schema"] = json::object();
        expect_chat_400(c, "admission: json_schema wrapper rejects an empty schema",
                        chat_body({ { "response_format", rf } }), "must not be empty");
    }
    expect_chat_400(c, "admission: json_schema strict conversion rejects an unsupported pattern",
                    chat_body({ { "response_format",
                                  json_schema_rf(json::parse(R"({"type":"object","properties":{"a":{"type":"string","pattern":"x"}},"required":["a"],"additionalProperties":false})"),
                                               false) } }),
                    "pattern");
    expect_chat_400(c, "admission: invalid schema type is rejected",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"not-a-real-type"})"), false) } }),
                    "unrecognized type");
    expect_chat_400(c, "admission: schema rejects number minimum constraints",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"number","minimum":10})"), false) } }),
                    "minimum");
    expect_chat_400(c, "admission: schema rejects oneOf",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"oneOf":[{"type":"string"},{"type":"integer"}]})"), false) } }),
                    "oneOf");
    expect_chat_400(c, "admission: schema rejects pattern combined with enum",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"string","enum":["a"],"pattern":"^a$"})"), false) } }),
                    "pattern");
    expect_chat_400(c, "admission: schema rejects exclusiveMinimum overflow",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"integer","exclusiveMinimum":9223372036854775807})"), false) } }),
                    "exclusiveMinimum");
    expect_chat_400(c, "admission: schema rejects minimum with exclusiveMinimum",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"integer","minimum":5,"exclusiveMinimum":1})"), false) } }),
                    "exclusiveMinimum");
    expect_chat_400(c, "admission: schema rejects maximum with exclusiveMaximum",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"integer","maximum":5,"exclusiveMaximum":9})"), false) } }),
                    "exclusiveMaximum");
    expect_chat_400(c, "admission: schema rejects pattern combined with minLength",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"string","pattern":"^a+$","minLength":2})"), false) } }),
                    "pattern");
    expect_chat_400(c, "admission: schema rejects format combined with maxLength",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"string","format":"date","maxLength":5})"), false) } }),
                    "format");
    expect_chat_400(c, "admission: schema rejects unsigned integer bound above INT64_MAX",
                    chat_body({ { "response_format", json_schema_rf(json::parse(R"({"type":"integer","maximum":18446744073709551615})"), false) } }),
                    "out of range");
    {
        common_params base = c.params_base;
        base.antiprompt = { "</assistant>" };
        bool ok = false;
        try {
            json body = chat_body({ { "response_format", json_schema_rf(schema, false) } });
            const json parsed = oaicompat_chat_params_parse(body, c.opt);
            const task_params p = server_schema::eval_llama_cmpl_schema(c.vocab, base, c.logit_bias_eog, parsed);
            ok = !p.sampling.grammar.empty() && p.antiprompt.empty();
        } catch (const std::exception &) {
            ok = false;
        }
        report(ok, "admission: enforceable grammar clears CLI/template antiprompts");
        const constrained_check_ctx direct{ c.vocab, base, c.logit_bias_eog, c.opt };
        expect_direct_ok(direct, "admission: direct grammar clears inherited CLI antiprompt",
                         direct_body({ { "grammar", "root ::= \"x\"" } }),
                         [](const task_params & p) { return !p.sampling.grammar.empty() && p.antiprompt.empty(); });
        expect_direct_400(direct, "admission: direct grammar still rejects explicit stop with CLI antiprompt",
                          direct_body({ { "grammar", "root ::= \"x\"" }, { "stop", "x" } }), "stop");
    }

    // stop strings / ignore_eos / reasoning budgets on enforceable output
    expect_chat_400(c, "admission: json_object rejects a non-empty string stop",
                    chat_body({ { "response_format", { { "type", "json_object" } } }, { "stop", "}" } }),
                    "stop");
    expect_chat_400(c, "admission: json_object rejects a non-empty stop array",
                    chat_body({ { "response_format", { { "type", "json_object" } } }, { "stop", json::array({ "}" }) } }),
                    "stop");
    expect_chat_ok(c, "admission: json_object allows an empty stop string",
                   chat_body({ { "response_format", { { "type", "json_object" } } }, { "stop", "" } }),
                   [](const task_params & p) { return p.sampling.reasoning_budget_tokens == -1; });
    expect_chat_400(c, "admission: json_object rejects ignore_eos true",
                    chat_body({ { "response_format", { { "type", "json_object" } } }, { "ignore_eos", true } }),
                    "ignore_eos");
    expect_chat_ok(c, "admission: json_object allows ignore_eos false",
                   chat_body({ { "response_format", { { "type", "json_object" } } }, { "ignore_eos", false } }),
                   [](const task_params & p) { return !p.sampling.ignore_eos; });

    const char * const budget_fields[] = {
        "reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget", "thinking_budget" };
    for (const char * f : budget_fields) {
        expect_chat_400(c, std::string("admission: json_object rejects explicit ") + f + " 64",
                        chat_body({ { "response_format", { { "type", "json_object" } } }, { f, 64 } }),
                        "reasoning budget");
        expect_chat_ok(c, std::string("admission: json_object allows explicit ") + f + " -1",
                       chat_body({ { "response_format", { { "type", "json_object" } } }, { f, -1 } }),
                       [](const task_params & p) { return p.sampling.reasoning_budget_tokens == -1; });
    }
    expect_chat_400(c, "admission: json_object rejects reasoning.max_tokens 64",
                    chat_body({ { "response_format", { { "type", "json_object" } } },
                                { "reasoning", { { "max_tokens", 64 } } } }),
                    "reasoning budget");
    expect_chat_ok(c, "admission: json_object allows reasoning.max_tokens -1",
                   chat_body({ { "response_format", { { "type", "json_object" } } },
                               { "reasoning", { { "max_tokens", -1 } } } }),
                   [](const task_params & p) { return p.sampling.reasoning_budget_tokens == -1; });
    expect_chat_ok(c, "admission: unconstrained chat still inherits the server budget default",
                   chat_body({ { "reasoning_budget_tokens", 64 } }),
                   [](const task_params & p) { return p.sampling.reasoning_budget_tokens == 64; });
    expect_chat_ok(c, "admission: unconstrained chat inherits the configured server default",
                   chat_body(), [&](const task_params & p) {
                       return p.sampling.reasoning_budget_tokens == c.params_base.sampling.reasoning_budget_tokens;
                   });

    // tools conflict with schemas/grammar, but tools-only grammars stay unenforced (budget allowed)
    const json tool = json::parse(R"({"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}})");
    const json tools = json::array({ tool });
    expect_chat_400(c, "admission: tools with response_format json_object is rejected",
                    chat_body({ { "tools", tools }, { "tool_choice", "required" },
                                { "response_format", { { "type", "json_object" } } } }),
                    "schema constraint");
    expect_chat_400(c, "admission: tools with body grammar is rejected",
                    chat_body({ { "tools", tools }, { "tool_choice", "required" },
                                { "grammar", "root ::= \"x\"" } }),
                    "grammar");
    expect_chat_ok(c, "admission: tools auto with explicit budget stays allowed (tool_calls unenforced)",
                   chat_body({ { "tools", tools }, { "tool_choice", "auto" }, { "reasoning_budget_tokens", 64 } }),
                   [](const task_params & p) {
                       return p.sampling.grammar.empty() ||
                              (p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_TOOL_CALLS && p.sampling.grammar_lazy);
                   });
    expect_chat_ok(c, "admission: tools required with explicit budget stays allowed (tool_calls unenforced)",
                   chat_body({ { "tools", tools }, { "tool_choice", "required" }, { "reasoning_budget_tokens", 64 } }),
                   [](const task_params & p) {
                       return p.sampling.grammar.empty() ||
                              p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_TOOL_CALLS;
                   });

    // raw grammar that this template/parser cannot turn into a grammar must be refused
    expect_chat_400(c, "admission: raw body grammar with no produced grammar is rejected",
                    chat_body({ { "grammar", "root ::= \"x\"" } }), "did not produce a grammar");
    expect_chat_400(c, "admission: body json_schema and body grammar together are rejected",
                    chat_body({ { "json_schema", schema }, { "grammar", "root ::= \"x\"" } }),
                    "Cannot use both");
    expect_chat_400(c, "admission: body json_schema conflicts with response_format json_schema",
                    chat_body({ { "json_schema", schema }, { "response_format", json_schema_rf(schema) } }),
                    "Cannot combine");
    expect_chat_ok(c, "admission: body-level empty json_schema means any object",
                   chat_body({ { "json_schema", json::object() } }),
                   [](const task_params & p) {
                       return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                              p.sampling.reasoning_budget_tokens == -1;
                   });

    // direct /completion admission through eval_llama_cmpl_schema
    expect_direct_ok(c, "admission: direct json_schema accepted, inherited budget disabled",
                     direct_body({ { "json_schema", schema } }),
                     [](const task_params & p) {
                         return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                                !p.sampling.grammar_lazy && p.sampling.reasoning_budget_tokens == -1;
                     });
    expect_direct_ok(c, "admission: direct grammar accepted as USER, inherited budget disabled",
                     direct_body({ { "grammar", "root ::= \"yes\" | \"no\"" } }),
                     [](const task_params & p) {
                         return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_USER &&
                                !p.sampling.grammar_lazy && p.sampling.reasoning_budget_tokens == -1;
                     });
    expect_direct_400(c, "admission: direct json_schema and grammar together are rejected",
                      direct_body({ { "json_schema", schema }, { "grammar", "root ::= \"x\"" } }),
                      "Cannot use both");
    expect_direct_400(c, "admission: direct grammar_lazy true with USER grammar is rejected",
                      direct_body({ { "grammar", "root ::= \"x\"" }, { "grammar_lazy", true } }),
                      "grammar_lazy");
    expect_direct_400(c, "admission: direct grammar with a stop string is rejected",
                      direct_body({ { "grammar", "root ::= \"x\"" }, { "stop", "x" } }), "stop");
    expect_direct_400(c, "admission: direct json_schema with a stop array is rejected",
                      direct_body({ { "json_schema", schema }, { "stop", json::array({ "x" }) } }), "stop");
    expect_direct_ok(c, "admission: direct grammar allows an empty stop",
                     direct_body({ { "grammar", "root ::= \"x\"" }, { "stop", "" } }),
                     [](const task_params & p) { return p.sampling.reasoning_budget_tokens == -1; });
    expect_direct_400(c, "admission: direct grammar rejects ignore_eos true",
                      direct_body({ { "grammar", "root ::= \"x\"" }, { "ignore_eos", true } }), "ignore_eos");
    expect_direct_400(c, "admission: direct json_schema rejects explicit reasoning_budget_tokens 64",
                      direct_body({ { "json_schema", schema }, { "reasoning_budget_tokens", 64 } }),
                      "reasoning budget");
    expect_direct_ok(c, "admission: direct json_schema allows explicit reasoning_budget_tokens -1",
                     direct_body({ { "json_schema", schema }, { "reasoning_budget_tokens", -1 } }),
                     [](const task_params & p) { return p.sampling.reasoning_budget_tokens == -1; });
    expect_direct_400(c, "admission: direct grammar rejects reasoning.max_tokens 64",
                      direct_body({ { "grammar", "root ::= \"x\"" }, { "reasoning", { { "max_tokens", 64 } } } }),
                      "reasoning budget");
    expect_direct_400(c, "admission: direct invalid schema type is rejected",
                      direct_body({ { "json_schema", json::parse(R"({"type":"not-a-real-type"})") } }),
                      "unrecognized type");
    expect_direct_400(c, "admission: direct unanchored pattern is rejected",
                      direct_body({ { "json_schema", json::parse(R"({"type":"string","pattern":"x"})") } }),
                      "pattern");
    expect_direct_ok(c, "admission: direct json_schema clears a caller-supplied generation_prompt",
                     direct_body({ { "json_schema", json::parse(R"({"const":true})") }, { "generation_prompt", "true" } }),
                     [](const task_params & p) {
                         return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                                p.sampling.generation_prompt.empty() && p.chat_parser_params.generation_prompt.empty();
                     });
    {
        const auto prev_fmt = c.opt.reasoning_format;
        c.opt.reasoning_format = COMMON_REASONING_FORMAT_NONE;
        expect_chat_400(c, "admission: schema rejects reasoning_format none on a thinking template",
                        chat_body({ { "response_format", json_schema_rf(schema, false) } }),
                        "reasoning_format");
        c.opt.reasoning_format = prev_fmt;
    }
    {
        const auto prev_pure = c.opt.force_pure_content;
        c.opt.force_pure_content = true;
        const outcome o = run_chat(c, chat_body({ { "response_format", json_schema_rf(schema, false) } }));
        bool ok = o.status == 200 && o.has_params;
        if (ok) {
            server_grammar::server_slot_grammar sg;
            std::string err;
            ok = sg.init(c.vocab, common_grammar_value(o.params.sampling.grammar), o.params.sampling.grammar.type,
                         o.params.chat_parser_params.generation_prompt, fnfl_token_mask_words(), err);
        }
        report(ok, "admission: pure-content schema grammar consumes the template generation prefix",
               ok ? "" : describe(o));
        c.opt.force_pure_content = prev_pure;
    }
    expect_direct_ok(c, "admission: direct empty json_schema means any object",
                     direct_body({ { "json_schema", json::object() } }),
                     [](const task_params & p) {
                         return p.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
                                p.sampling.reasoning_budget_tokens == -1;
                     });
    expect_direct_ok(c, "admission: direct unconstrained request inherits server budget",
                     direct_body(), [&](const task_params & p) {
                         return p.sampling.reasoning_budget_tokens == c.params_base.sampling.reasoning_budget_tokens;
                     });

    return g_fail - before;
}

} // namespace

int constrained_check(const constrained_check_ctx & c) {
    const int before = g_fail;
    admission_checks(c);
    grammar_runtime_checks(c);
    differential_mask_checks(c);
    std::printf("constrained-check: %s (%d failed)\n", g_fail - before == 0 ? "PASS" : "FAIL", g_fail - before);
    return g_fail - before;
}
