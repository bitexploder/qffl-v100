// QFFL (FL2): vendored from upstream llama.cpp v0.4.1 (commit b29c606e28a01b1bc8c1351026a0fa6e616bf6c4).
// QFFL additions over that baseline (everything else is upstream code):
//   - the unused "llama-sampler.h" include is dropped (QFFL has no samplers);
//   - the public C-ABI wrappers at the bottom of this file (llama_grammar_init/free/accept_token_id/
//     mask, declared in include/llama.h), which never let exceptions or aborts cross the ABI;
//   - the llama_grammar_mask fast-path layer below: a per-vocab piece cache (decoded code points,
//     EOG/empty/NUL classification, prefix trie over sorted pieces), self-looping-stack closure,
//     a prefix-sharing walk over the piece trie, and per-grammar memoization of finished masks;
//   - the per-vocab piece cache is owned by struct llama_vocab (src/llama-vocab.h), so it dies with
//     the vocab instead of outliving it under a recycled address;
//   - parser hardening: checked repetition arithmetic, a max rule count, a grouping-nesting depth
//     bound, and a transitive-nullable left-recursion check (see MAX_GRAMMAR_RULES and
//     MAX_GRAMMAR_GROUP_DEPTH below).

#include "llama-grammar.h"

#include "llama-impl.h"
#include "llama-vocab.h"

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>

#define MAX_REPETITION_THRESHOLD 2000

// QFFL: bound on the total number of rules a single grammar may expand to. Repetition desugaring
// (handle_repetitions) and grouping both synthesize rules, so without a cap a crafted grammar
// (e.g. "a"{2000}{2000}...) can grow the rule table without bound during parse. The cap also
// bounds the C++ recursion depth of llama_grammar_detect_left_recursion, which additionally has
// its own explicit bound (MAX_RECURSION_DEPTH) below.
#define MAX_GRAMMAR_RULES 16384

// QFFL: bound on nested "(" grouping during parse. Each level of nesting is two parser frames
// (parse_alternates + parse_sequence); real grammars nest a handful deep.
#define MAX_GRAMMAR_GROUP_DEPTH 64

// QFFL: bound on the total number of grammar elements (an element is one char/rule-ref/alt/end).
// Repetition desugaring copies the preceding elements; without this cap a long literal repeated
// {2000} would allocate billions of elements before the rule-count check could see it.
#define MAX_GRAMMAR_ELEMENTS 131072

// QFFL: bound on stack expansion. `llama_grammar_advance_stack` enumerates every way a stack can
// expand through nullable/alternating rule references; K chained nullable pairs (`r0 ::= r1 r1`,
// `r1 ::= r2 r2`, ...) produce O(2^K) distinct stacks while passing every parser bound and having
// no left recursion. Cap the distinct stack states and the work spent in one expansion call, and
// reject (throw, caught by the C ABI wrapper as nullptr) instead of stalling the inference loop.
#define MAX_GRAMMAR_STACKS 8192
#define MAX_GRAMMAR_ADVANCE_STEPS 262144

//
// helpers
//

// NOTE: assumes valid utf8 (but checks for overrun)
static std::pair<uint32_t, const char *> decode_utf8(const char * src) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t  first_byte = static_cast<uint8_t>(*src);
    uint8_t  highbits   = first_byte >> 4;
    int      len        = lookup[highbits];
    uint8_t  mask       = (1 << (8 - len)) - 1;
    uint32_t value      = first_byte & mask;
    const char * end    = src + len; // may overrun!
    const char * pos    = src + 1;
    for ( ; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
    }
    return std::make_pair(value, pos);
}

static std::pair<std::vector<uint32_t>, llama_partial_utf8> decode_utf8(
        const std::string & src,
        llama_partial_utf8 partial_start) {
    static const int      lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char          * pos      = src.c_str();
    std::vector<uint32_t> code_points;

    // common english strings have the same number of codepoints and bytes. `+ 1` for the terminating 0.
    code_points.reserve(src.size() + 1);
    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    // continue previous decode, if applicable
    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            // invalid sequence, abort
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, -1 });
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.push_back(value);
    }

    // decode any subsequent utf-8 sequences, which may end in an incomplete one
    while (*pos != 0) {
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits   = first_byte >> 4;
        n_remain   = lookup[highbits] - 1;

        if (n_remain < 0) {
            // invalid sequence, abort
            code_points.clear();
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, n_remain });
        }

        uint8_t mask  = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.push_back(value);
        }
    }
    code_points.push_back(0);

    return std::make_pair(std::move(code_points), llama_partial_utf8{ value, n_remain });
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char *> parse_hex(const char * src, int size) {
    const char * pos   = src;
    const char * end   = src + size;
    uint32_t     value = 0;
    for ( ; pos < end && *pos; pos++) {
        value <<= 4;
        char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += c - 'a' + 10;
        } else if ('A' <= c && c <= 'F') {
            value += c - 'A' + 10;
        } else if ('0' <= c && c <= '9') {
            value += c - '0';
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return std::make_pair(value, pos);
}

static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
            (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

static const char * parse_name(const char * src) {
    const char * pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

static const char * parse_int(const char * src) {
    const char * pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex(src + 2, 2);
            case 'u': return parse_hex(src + 2, 4);
            case 'U': return parse_hex(src + 2, 8);
            case 't': return std::make_pair('\t', src + 2);
            case 'r': return std::make_pair('\r', src + 2);
            case 'n': return std::make_pair('\n', src + 2);
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-':
                      return std::make_pair(src[1], src + 2);
            default:
                      throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char *> parse_token(const llama_vocab * vocab, const char * src) {
    const char * pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id]>
    if (*pos == '[') {
        pos++;
        const char * int_end = parse_int(pos);
        uint32_t token_id = std::stoul(std::string(pos, int_end - pos));
        pos = int_end;
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return std::make_pair(token_id, pos);
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    // Parse <token> and tokenize to obtain the token id
    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    llama_token tokens[2];
    int32_t n_tokens = vocab->tokenize(src, static_cast<int32_t>(pos - src), tokens, 2, false, true);
    if (n_tokens != 1) {
        // must tokenize to exactly 1 token
        throw std::runtime_error("invalid token '" + std::string(src, pos - src) + "'");
    }
    return std::make_pair(tokens[0], pos);
}

static void print_grammar_char(FILE * file, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) {
        fprintf(file, "%c", static_cast<char>(c));
    } else {
        // cop out of encoding UTF-8
        fprintf(file, "<U+%04X>", c);
    }
}

static bool is_char_element(llama_grammar_element elem) {
    switch (elem.type) {
        case LLAMA_GRETYPE_CHAR:           return true;
        case LLAMA_GRETYPE_CHAR_NOT:       return true;
        case LLAMA_GRETYPE_CHAR_ALT:       return true;
        case LLAMA_GRETYPE_CHAR_RNG_UPPER: return true;
        case LLAMA_GRETYPE_CHAR_ANY:       return true;
        default:                           return false;
    }
}

static void print_rule_binary(FILE * file, const llama_grammar_rule & rule) {
    for (auto elem : rule) {
        switch (elem.type) {
            case LLAMA_GRETYPE_END:            fprintf(file, "END");            break;
            case LLAMA_GRETYPE_ALT:            fprintf(file, "ALT");            break;
            case LLAMA_GRETYPE_RULE_REF:       fprintf(file, "RULE_REF");       break;
            case LLAMA_GRETYPE_CHAR:           fprintf(file, "CHAR");           break;
            case LLAMA_GRETYPE_CHAR_NOT:       fprintf(file, "CHAR_NOT");       break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER: fprintf(file, "CHAR_RNG_UPPER"); break;
            case LLAMA_GRETYPE_CHAR_ALT:       fprintf(file, "CHAR_ALT");       break;
            case LLAMA_GRETYPE_CHAR_ANY:       fprintf(file, "CHAR_ANY");       break;
            case LLAMA_GRETYPE_TOKEN:          fprintf(file, "TOKEN");          break;
            case LLAMA_GRETYPE_TOKEN_NOT:      fprintf(file, "TOKEN_NOT");      break;
        }
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
            case LLAMA_GRETYPE_ALT:
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "(%u) ", elem.value);
                break;
            case LLAMA_GRETYPE_CHAR:
            case LLAMA_GRETYPE_CHAR_NOT:
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
            case LLAMA_GRETYPE_CHAR_ALT:
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, "(\"");
                print_grammar_char(file, elem.value);
                fprintf(file, "\") ");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
        }
    }
    fprintf(file, "\n");
}

static void print_rule(
        FILE     * file,
        uint32_t   rule_id,
        const llama_grammar_rule & rule,
        const std::map<uint32_t, std::string> & symbol_id_names) {
    if (rule.empty() || rule.back().type != LLAMA_GRETYPE_END) {
        throw std::runtime_error(
            "malformed rule, does not end with LLAMA_GRETYPE_END: " + std::to_string(rule_id));
    }
    fprintf(file, "%s ::= ", symbol_id_names.at(rule_id).c_str());
    for (size_t i = 0, end = rule.size() - 1; i < end; i++) {
        llama_grammar_element elem = rule[i];
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
                throw std::runtime_error(
                    "unexpected end of rule: " + std::to_string(rule_id) + "," +
                    std::to_string(i));
            case LLAMA_GRETYPE_ALT:
                fprintf(file, "| ");
                break;
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "%s ", symbol_id_names.at(elem.value).c_str());
                break;
            case LLAMA_GRETYPE_CHAR:
                fprintf(file, "[");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_NOT:
                fprintf(file, "[^");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_RNG_UPPER without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ALT:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_ALT without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, ".");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
        }
        if (is_char_element(elem)) {
            switch (rule[i + 1].type) {
                case LLAMA_GRETYPE_CHAR_ALT:
                case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                case LLAMA_GRETYPE_CHAR_ANY:
                    break;
                default:
                    fprintf(file, "] ");
            }
        }
    }
    fprintf(file, "\n");
}

//
// Regex utilities
//

size_t llama_grammar_trigger_pattern::find(const std::string & input) const {
    auto find_start_pos = [](const std::smatch & match) {
        // get from the first matched capturing group to the end of the string
        size_t start = std::string::npos;
        for (auto i = 1u; i < match.size(); i++) {
            if (match.length(i) > 0) {
                start = match.position(i);
                break;
            }
        }
        if (start == std::string::npos) {
            start = match.position(0);
        }
        return start;
    };

    if (!pattern.empty() && pattern.front() == '^' && pattern.back() == '$') {
        // match against the entire input
        std::smatch match;
        if (std::regex_match(input, match, regex)) {
            return find_start_pos(match);
        }
    }

    // search anywhere
    std::smatch match;
    if (std::regex_search(input, match, regex)) {
        return find_start_pos(match);
    }

    return std::string::npos;
}


//
// implementation
//

uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}

uint32_t llama_grammar_parser::generate_symbol_id(const std::string & base_name) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
    return next_id;
}

void llama_grammar_parser::add_rule(uint32_t rule_id, const llama_grammar_rule & rule) {
    if (rules.size() <= rule_id) {
        if (rule_id >= MAX_GRAMMAR_RULES) {
            throw std::runtime_error("grammar expands beyond the maximum number of rules, please reduce the number of repetitions or rule complexity");
        }
        rules.resize(rule_id + 1);
    }
    const size_t old_size = rules[rule_id].size();
    if (total_elements - old_size + rule.size() > MAX_GRAMMAR_ELEMENTS) {
        throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or rule complexity");
    }
    total_elements = total_elements - old_size + rule.size();
    rules[rule_id] = rule;
}

const char * llama_grammar_parser::parse_alternates(
        const char        * src,
        const std::string & rule_name,
        uint32_t            rule_id,
        bool                is_nested) {
    llama_grammar_rule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested);
    while (*pos == '|') {
        rule.push_back({LLAMA_GRETYPE_ALT, 0});
        if (rule.size() > MAX_GRAMMAR_ELEMENTS) {
            throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or rule complexity");
        }
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested);
    }
    rule.push_back({LLAMA_GRETYPE_END, 0});
    add_rule(rule_id, rule);
    return pos;
}

const char * llama_grammar_parser::parse_sequence(
        const char         * src,
        const std::string  & rule_name,
        llama_grammar_rule & rule,
        bool               is_nested) {
    size_t last_sym_start = rule.size();
    const char * pos = src;
    uint64_t n_prev_rules = 1;

    // QFFL: contract for the lambda below: has_max == false means "no maximum" (`*` and `+`
    // desugars); `{m,n}` always passes has_max == true, so an explicit `{0,18446744073709551615}`
    // is a finite bound that is rejected as oversized rather than aliasing the omitted sentinel.
    auto handle_repetitions = [&](uint64_t min_times, bool has_max, uint64_t max_times) {
        const bool no_max = !has_max;
        if (last_sym_start == rule.size()) {
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
        }

        // apply transformation to previous symbol (last_sym_start to end) according to
        // the following rewrite rules:
        // S{m,n} --> S S S (m times) S'(n-m)
        //            S'(x)   ::= S S'(x-1) |
        //            (... n-m definitions of these S' rules ...)
        //            S'(1)   ::= S |
        // S{m,} -->  S S S (m times) S'
        //            S'     ::= S S' |
        // S*     --> S{0,}
        //        --> S'     ::= S S' |
        // S+     --> S{1,}
        //        --> S S'
        //            S'     ::= S S' |
        // S?     --> S{0,1}
        //        --> S'
        //            S'     ::= S |

        llama_grammar_rule prev_rule(rule.begin() + last_sym_start, rule.end());
        // Calculate the total number of rules that will be generated by this repetition
        uint64_t total_rules = 1; // Start with 1 for the original rule
        if (!no_max && max_times > 0) {
            total_rules = max_times;
        } else if (min_times > 0) {
            total_rules = min_times;
        }

        // QFFL: checked form of n_prev_rules * total_rules > MAX_REPETITION_THRESHOLD (the
        // multiplication could overflow uint64_t before the check); total_rules is always >= 1.
        if (n_prev_rules > MAX_REPETITION_THRESHOLD / total_rules) {
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        }

        // QFFL: bound element expansion before allocating it. Repeating the previous elements
        // min_times times and synthesizing n_opt trailing rules can each grow the grammar by more
        // than MAX_GRAMMAR_ELEMENTS; check with division so no product can overflow.
        const uint64_t min_repeat_extra = min_times > 0 ? min_times - 1 : 0;
        const uint64_t prev_size = uint64_t(prev_rule.size());
        if (rule.size() > MAX_GRAMMAR_ELEMENTS ||
                (prev_size > 0 && min_repeat_extra > MAX_GRAMMAR_ELEMENTS / prev_size) ||
                (prev_size > 0 && min_repeat_extra * prev_size > MAX_GRAMMAR_ELEMENTS - rule.size())) {
            throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or literal length");
        }
        // QFFL: max_times < min_times is rejected at parse time (the "{m,n}" branch throws), so
        // max_times - min_times below cannot wrap; keep the assertion documenting that.
        GGML_ASSERT(no_max || max_times >= min_times);
        const uint64_t n_opt = no_max ? 1 : max_times - min_times;
        if (n_opt > 0 && (prev_size + 2 > MAX_GRAMMAR_ELEMENTS / n_opt)) {
            throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or literal length");
        }

        if (min_times == 0) {
            rule.resize(last_sym_start);
        } else {
            // Repeat the previous elements (min_times - 1) times
            for (uint64_t i = 1; i < min_times; i++) {
                rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }
        }
        if (rule.size() > MAX_GRAMMAR_ELEMENTS) {
            throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or literal length");
        }

        uint32_t last_rec_rule_id = 0;
        llama_grammar_rule rec_rule(prev_rule);
        for (uint64_t i = 0; i < n_opt; i++) {
            rec_rule.resize(prev_rule.size());
            uint32_t rec_rule_id = generate_symbol_id( rule_name);
            if (i > 0 || no_max) {
                rec_rule.push_back({LLAMA_GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
            }
            rec_rule.push_back({LLAMA_GRETYPE_ALT, 0});
            rec_rule.push_back({LLAMA_GRETYPE_END, 0});
            add_rule( rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }
        if (n_opt > 0) {
            rule.push_back({LLAMA_GRETYPE_RULE_REF, last_rec_rule_id});
        }
        if (rule.size() > MAX_GRAMMAR_ELEMENTS) {
            throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or literal length");
        }
        n_prev_rules *= total_rules;
        GGML_ASSERT(n_prev_rules >= 1);
    };

    while (*pos) {
        if (*pos == '"') { // literal string
            pos++;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                rule.push_back({LLAMA_GRETYPE_CHAR, char_pair.first});
                if (rule.size() > MAX_GRAMMAR_ELEMENTS) {
                    throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce literal length");
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') { // char range(s)
            pos++;
            enum llama_gretype start_type = LLAMA_GRETYPE_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = LLAMA_GRETYPE_CHAR_NOT;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                enum llama_gretype type = last_sym_start < rule.size()
                    ? LLAMA_GRETYPE_CHAR_ALT
                    : start_type;

                rule.push_back({type, char_pair.first});
                if (rule.size() > MAX_GRAMMAR_ELEMENTS) {
                    throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce char-class length");
                }
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto endchar_pair = parse_char(pos + 1);
                         pos          = endchar_pair.second;
                    rule.push_back({LLAMA_GRETYPE_CHAR_RNG_UPPER, endchar_pair.first});
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') { // token
            auto type = LLAMA_GRETYPE_TOKEN;
            if (*pos == '!') { // token inverse
                type = LLAMA_GRETYPE_TOKEN_NOT;
                pos++;
            }
            auto token_pair = parse_token(vocab, pos);
            const char * token_end  = token_pair.second;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({type, token_pair.first});
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) { // rule reference
            const char * name_end    = parse_name(pos);
            uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_RULE_REF, ref_rule_id});
        } else if (*pos == '(') { // grouping
            // parse nested alternates into synthesized rule
            pos = parse_space(pos + 1, true);
            // QFFL: bound nesting depth; each level costs two parser frames and can synthesize
            // rules, so deeply nested grouping is a cheap way to blow the stack or the rule table.
            if (++group_depth > MAX_GRAMMAR_GROUP_DEPTH) {
                throw std::runtime_error(std::string("grouping nested too deeply (max ") + std::to_string(MAX_GRAMMAR_GROUP_DEPTH) + " levels)");
            }
            uint32_t n_rules_before = symbol_ids.size();
            uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true);
            --group_depth;
            n_prev_rules = std::max(1u, (uint32_t)symbol_ids.size() - n_rules_before);
            last_sym_start = rule.size();
            // output reference to synthesized rule
            rule.push_back({LLAMA_GRETYPE_RULE_REF, sub_rule_id});
            if (*pos != ')') {
                throw std::runtime_error(std::string("expecting ')' at ") + pos);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') { // any char
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_CHAR_ANY, 0});
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, false, 0);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, false, 0);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, true, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);

            if (!is_digit_char(*pos)) {
                throw std::runtime_error(std::string("expecting an int at ") + pos);
            }
            const char * int_end = parse_int(pos);
            uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
            pos = parse_space(int_end, is_nested);

            bool     has_max   = true;
            uint64_t max_times = 0;

            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);

                if (is_digit_char(*pos)) {
                    const char * int_end = parse_int(pos);
                    max_times = std::stoull(std::string(pos, int_end - pos));
                    pos = parse_space(int_end, is_nested);
                } else {
                    has_max = false; // "{m,}" has no upper bound
                }

                if (*pos != '}') {
                    throw std::runtime_error(std::string("expecting '}' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD) {
                throw std::runtime_error(std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            if (has_max && max_times > MAX_REPETITION_THRESHOLD) {
                // QFFL: a finite max above the threshold used to be silently clamped to UINT64_MAX
                // (i.e. treated as unbounded), which turns "{2001,3000}" into "2001 or more".
                // Reject it instead of changing the meaning of the grammar. Because has_max
                // distinguishes an omitted bound from an explicit one, an explicit
                // "{0,18446744073709551615}" is rejected here too instead of aliasing the sentinel.
                throw std::runtime_error(std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            if (has_max && max_times < min_times) {
                throw std::runtime_error(std::string("expecting the upper repetition bound to be >= the lower bound at ") + pos);
            }
            handle_repetitions(min_times, has_max, max_times);
        } else {
            break;
        }
        if (rule.size() > MAX_GRAMMAR_ELEMENTS) {
            throw std::runtime_error("grammar expands beyond the maximum number of elements, please reduce the number of repetitions or rule complexity");
        }
    }
    return pos;
}

const char * llama_grammar_parser::parse_rule(const char * src) {
    const char * name_end = parse_name(src);
    const char * pos      = parse_space(name_end, false);
    size_t       name_len = name_end - src;
    uint32_t     rule_id  = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
        throw std::runtime_error(std::string("expecting ::= at ") + pos);
    }
    pos = parse_space(pos + 3, true);

    pos = parse_alternates(pos, name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        throw std::runtime_error(std::string("expecting newline or end at ") + pos);
    }
    return parse_space(pos, true);
}

bool llama_grammar_parser::parse(const char * src) {
    try {
        const char * pos = parse_space(src, true);
        while (*pos) {
            pos = parse_rule(pos);
        }
        // Validate the state to ensure that all rules are defined
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                    // Ensure that the rule at that location exists
                    if (elem.value >= rules.size() || rules[elem.value].empty()) {
                        // Get the name of the rule that is missing
                        for (const auto & kv : symbol_ids) {
                            if (kv.second == elem.value) {
                                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
        rules.clear();
        return false;
    }

    return true;
}

void llama_grammar_parser::print(FILE * file) {
    try {
        std::map<uint32_t, std::string> symbol_id_names;
        for (const auto & kv : symbol_ids) {
            symbol_id_names[kv.second] = kv.first;
        }
        for (size_t i = 0, end = rules.size(); i < end; i++) {
            // fprintf(file, "%zu: ", i);
            // print_rule_binary(file, rules[i]);
            print_rule(file, uint32_t(i), rules[i], symbol_id_names);
            // fprintf(file, "\n");
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
    }
}

llama_grammar_stack llama_grammar_parser::c_rules() const {
    llama_grammar_stack ret;
    ret.reserve(rules.size());
    for (const auto & rule : rules) {
        ret.push_back(rule.data());
    }
    return ret;
}

// returns true iff pos points to the end of one of the definitions of a rule
static bool llama_grammar_is_end_of_sequence(const llama_grammar_element * pos) {
    switch (pos->type) {
        case LLAMA_GRETYPE_END: return true;  // NOLINT
        case LLAMA_GRETYPE_ALT: return true;  // NOLINT
        default:                return false;
    }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_char(
        const llama_grammar_element * pos,
        const uint32_t                chr) {
    bool found            = false;
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;

    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT); // NOLINT

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            found = true;
            pos += 1;
        } else {
            // exact char match, e.g. [a] or "a"
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static bool llama_grammar_match_partial_char(
        const llama_grammar_element * pos,
        const llama_partial_utf8      partial_utf8) {
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;
    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT);

    uint32_t partial_value = partial_utf8.value;
    int      n_remain      = partial_utf8.n_remain;

    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    // range of possible code points this partial UTF-8 sequence could complete to
    uint32_t low  = partial_value << (n_remain * 6);
    uint32_t high = low | ((1 << (n_remain * 6)) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            return true;
        } else {
            // exact char match, e.g. [a] or "a"
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return !is_positive_char;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
static bool llama_grammar_match_token(
    const llama_grammar_element * pos,
    const llama_token             token) {
    GGML_ASSERT(pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT);
    if (pos->type == LLAMA_GRETYPE_TOKEN) {
        return pos->value == static_cast<uint32_t>(token);
    }
    if (pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return pos->value != static_cast<uint32_t>(token);
    }
    return false;
}

struct llama_grammar_stack_less {
    bool operator()(const llama_grammar_stack & a, const llama_grammar_stack & b) const {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
            [](const llama_grammar_element * pa, const llama_grammar_element * pb) {
                return pa < pb;  // Compare pointer addresses
            }
        );
    }
};
using llama_grammar_stack_set = std::set<llama_grammar_stack, llama_grammar_stack_less>;

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element).
//
// Match the mask walk's per-starting-stack closure limit. Only terminal outputs are deduplicated
// across calls into the same new_stacks.
static void llama_grammar_advance_stack(
        const llama_grammar_rules  & rules,
        const llama_grammar_stack  & stack,
        llama_grammar_stacks & new_stacks,
        llama_grammar_stack_set & new_seen) {
    std::vector<llama_grammar_stack> todo;
    todo.push_back(stack);
    llama_grammar_stack_set visited;

    size_t steps = 0;

    while (!todo.empty()) {
        if (++steps > MAX_GRAMMAR_ADVANCE_STEPS) {
            throw std::runtime_error("grammar stack expansion exceeds the maximum size (grammar is too ambiguous)");
        }
        llama_grammar_stack curr_stack_candidate = std::move(todo.back());
        todo.pop_back();

        auto [curr_stack_it, inserted] = visited.insert(std::move(curr_stack_candidate));
        if (!inserted) {
            continue;
        }
        if (visited.size() > MAX_GRAMMAR_STACKS) {
            throw std::runtime_error("grammar stack expansion exceeds the maximum number of stacks");
        }
        const llama_grammar_stack & curr_stack = *curr_stack_it;

        if (curr_stack.empty()) {
            if (!new_seen.insert(curr_stack).second) {
                continue;
            }
            if (new_stacks.size() >= MAX_GRAMMAR_STACKS) {
                throw std::runtime_error("grammar stack expansion exceeds the maximum number of stacks");
            }
            new_stacks.emplace_back(curr_stack);
            continue;
        }

        const llama_grammar_element * pos = curr_stack.back();

        switch (pos->type) {
        case LLAMA_GRETYPE_RULE_REF: {
            const size_t                  rule_id = static_cast<size_t>(pos->value);
            const llama_grammar_element * subpos  = rules[rule_id].data();
            do {
                // init new stack without the top (pos)
                llama_grammar_stack next_stack(curr_stack.begin(), curr_stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    // if this rule ref is followed by another element, add that to stack
                    next_stack.push_back(pos + 1);
                }
                if (!llama_grammar_is_end_of_sequence(subpos)) {
                    // if alternate is nonempty, add to stack
                    next_stack.push_back(subpos);
                    // A terminal at the very start of a rule can only have been emitted by
                    // entering that rule with this same return stack. Its other alternatives
                    // (including an optional's empty suffix) are already queued or emitted.
                    if (subpos == rules[rule_id].data() && subpos->type != LLAMA_GRETYPE_RULE_REF &&
                            new_seen.count(next_stack)) {
                        break;
                    }
                }
                if (todo.size() + visited.size() >= MAX_GRAMMAR_STACKS) {
                    throw std::runtime_error("grammar stack expansion exceeds the maximum number of stacks");
                }
                todo.push_back(std::move(next_stack));
                while (!llama_grammar_is_end_of_sequence(subpos)) {
                    // scan to end of alternate def
                    subpos++;
                }
                if (subpos->type == LLAMA_GRETYPE_ALT) {
                    // there's another alternate def of this rule to process
                    subpos++;
                } else {
                    break;
                }
            } while (true);
            break;
        }
        case LLAMA_GRETYPE_CHAR:
        case LLAMA_GRETYPE_CHAR_NOT:
        case LLAMA_GRETYPE_CHAR_ANY:
        case LLAMA_GRETYPE_TOKEN:
        case LLAMA_GRETYPE_TOKEN_NOT:
            if (!new_seen.insert(curr_stack).second) {
                break;
            }
            if (new_stacks.size() >= MAX_GRAMMAR_STACKS) {
                throw std::runtime_error("grammar stack expansion exceeds the maximum number of stacks");
            }
            new_stacks.emplace_back(curr_stack);
            break;
        default:
            // end of alternate (LLAMA_GRETYPE_END, LLAMA_GRETYPE_ALT) or middle of char range
            // (LLAMA_GRETYPE_CHAR_ALT, LLAMA_GRETYPE_CHAR_RNG_UPPER); stack should never be left on
            // those
            GGML_ABORT("fatal error");
        }
    }
}

static void llama_grammar_advance_stack(
        const llama_grammar_rules  & rules,
        const llama_grammar_stack  & stack,
        llama_grammar_stacks & new_stacks) {
    llama_grammar_stack_set new_seen;
    GGML_ASSERT(new_stacks.empty());
    llama_grammar_advance_stack(rules, stack, new_stacks, new_seen);
}

static llama_grammar_candidates llama_grammar_reject_candidates(
        const llama_grammar_rules      & rules,
        const llama_grammar_stacks     & stacks,
        const llama_grammar_candidates & candidates) {
    GGML_ASSERT(!stacks.empty()); // REVIEW

    if (candidates.empty()) {
        return {};
    }

    auto rejects = llama_grammar_reject_candidates_for_stack(rules, stacks.front(), candidates);

    for (size_t i = 1, size = stacks.size(); i < size; ++i) {
        rejects = llama_grammar_reject_candidates_for_stack(rules, stacks[i], rejects);
    }

    return rejects;
}

// QFFL: bound on the C++ recursion depth of llama_grammar_detect_left_recursion. The depth is
// bounded by the rule count (MAX_GRAMMAR_RULES), but a 16384-deep chain of frames could still
// overflow a small worker-thread stack, so reject (conservatively, as left recursion) past this.
#define MAX_RECURSION_DEPTH 1024

// QFFL: transitive nullability. A rule is nullable if it has an empty alternative: one that is
// syntactically empty (starts with ALT/END) or whose elements are all RULE_REFs to nullable rules
// (e.g. "A ::= B C" with both B and C nullable). The previous in-DFS check only caught the
// syntactic case, so a left-recursion cycle reachable only through a nullable prefix
// (A ::= B C / B ::= D / D ::= "" | "x" / C ::= A "y") was missed and the stack interpreter
// would then spin at runtime. Worklist least fixed point over the rule graph: each alternative
// starts with a blocker count of its elements, and when a rule becomes nullable every alternative
// referencing it has its blocker count decremented; an alternative reaching zero makes its owner
// nullable. O(total elements) rather than O(n_rules * passes), so a 16k-rule grammar cannot make
// admission quadratic. All RULE_REFs are guaranteed in range by the callers (parse() validates,
// and the element-array init_impl re-validates); out-of-range refs are conservatively non-nullable.
static void llama_grammar_compute_nullable(
        const llama_grammar_rules & rules,
        std::vector<bool> & nullable) {
    struct alt_info {
        size_t owner;
        size_t blockers;
    };
    const size_t n_rules = rules.size();
    nullable.assign(n_rules, false);

    std::vector<alt_info> alts;
    std::vector<std::vector<size_t>> dependents(n_rules); // nullable rule -> alternatives referencing it

    for (size_t i = 0; i < n_rules; i++) {
        size_t current = alts.size();
        alts.push_back({ i, 0 });
        for (const auto & elem : rules[i]) {
            if (elem.type == LLAMA_GRETYPE_END) {
                break;
            }
            if (elem.type == LLAMA_GRETYPE_ALT) {
                current = alts.size();
                alts.push_back({ i, 0 });
                continue;
            }
            alts[current].blockers++;
            if (elem.type == LLAMA_GRETYPE_RULE_REF && elem.value < n_rules) {
                dependents[elem.value].push_back(current);
            }
        }
    }

    std::deque<uint32_t> queue;
    for (size_t a = 0; a < alts.size(); a++) {
        if (alts[a].blockers == 0) {
            const size_t owner = alts[a].owner;
            if (!nullable[owner]) {
                nullable[owner] = true;
                queue.push_back((uint32_t) owner);
            }
        }
    }
    while (!queue.empty()) {
        const size_t rule = queue.front();
        queue.pop_front();
        for (size_t a : dependents[rule]) {
            if (--alts[a].blockers == 0) {
                const size_t owner = alts[a].owner;
                if (!nullable[owner]) {
                    nullable[owner] = true;
                    queue.push_back((uint32_t) owner);
                }
            }
        }
    }
}

static bool llama_grammar_detect_left_recursion(
        const llama_grammar_rules & rules,
        size_t rule_index,
        size_t depth,
        std::vector<bool> * rules_visited,
        std::vector<bool> * rules_in_progress,
        const std::vector<bool> & nullable) {
    // QFFL: past the depth bound, conservatively report recursion (the caller rejects the grammar;
    // for a chain this deep that is the safe direction even though the message says "left recursion")
    if (depth > MAX_RECURSION_DEPTH) {
        return true;
    }

    if ((*rules_in_progress)[rule_index]) {
        return true;
    }

    (*rules_in_progress)[rule_index] = true;

    const llama_grammar_rule & rule = rules[rule_index];

    // Recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
    // be empty). Nullability is precomputed transitively by llama_grammar_compute_nullable.
    bool recurse_into_nonterminal = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == LLAMA_GRETYPE_RULE_REF && recurse_into_nonterminal) {
            if (llama_grammar_detect_left_recursion(rules, (size_t)rule[i].value, depth + 1, rules_visited, rules_in_progress, nullable)) {
                return true;
            }
            if (!nullable[(size_t)rule[i].value]) {
                recurse_into_nonterminal = false;
            }
        } else if (llama_grammar_is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

const llama_grammar_rules & llama_grammar_get_rules(const struct llama_grammar * grammar) {
    return grammar->rules;
}

llama_grammar_stacks & llama_grammar_get_stacks(struct llama_grammar * grammar) {
    return grammar->stacks;
}

static void llama_grammar_accept_chr(
        struct llama_grammar       & grammar,
        const llama_grammar_stack  & stack,
              uint32_t               chr,
              llama_grammar_stacks & new_stacks,
              llama_grammar_stack_set & new_seen) {
    if (stack.empty()) {
        return;
    }

    const llama_grammar_element * pos = stack.back();

    // ignore if this turns into a token
    if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return;
    }

    auto match = llama_grammar_match_char(pos, chr);
    if (match.first) {
        llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
        if (!llama_grammar_is_end_of_sequence(match.second)) {
            new_stack.push_back(match.second);
        }
        llama_grammar_advance_stack(grammar.rules, new_stack, new_stacks, new_seen);
    }
}

void llama_grammar_accept(struct llama_grammar * grammar, uint32_t chr) {
    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar->stacks.size());
    llama_grammar_stack_set stacks_new_seen;

    for (const auto & stack : grammar->stacks) {
        llama_grammar_accept_chr(*grammar, stack, chr, stacks_new, stacks_new_seen);
    }

    grammar->stacks = std::move(stacks_new);
}

llama_grammar_candidates llama_grammar_reject_candidates_for_stack(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates) {

    llama_grammar_candidates rejects;
    rejects.reserve(candidates.size());

    if (stack.empty()) {
        for (const auto & tok : candidates) {
            if (*tok.code_points != 0 || tok.partial_utf8.n_remain != 0) {
                rejects.push_back(tok);
            }
        }
        return rejects;
    }

    const llama_grammar_element * stack_pos = stack.back();

    // if the top of the stack is a token rule, then we only need to check the token id -- but
    // only at a token boundary. Once char rules have consumed part of the current token, a
    // token-id rule cannot match the leftover characters of that same token (accept_token
    // rejects it), so mask and accept agree the token is rejected.
    if (stack_pos->type == LLAMA_GRETYPE_TOKEN || stack_pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        for (const auto & tok : candidates) {
            if (*tok.code_points == 0) {
                if (tok.at_start) {
                    // the token began at the token rule; its id decides even if its piece is
                    // only an incomplete UTF-8 lead byte. A piece that is not valid UTF-8 at all
                    // (n_remain == -1, e.g. a lone continuation byte) is rejected regardless of
                    // its id: accept_token refuses it and the fast mask drops it at level 0.
                    if (tok.partial_utf8.n_remain < 0 ||
                            !llama_grammar_match_token(stack_pos, tok.id)) {
                        rejects.push_back(tok);
                    }
                } else if (tok.partial_utf8.n_remain != 0) {
                    // reached the end of a token consumed by char rules, reject iff it ended
                    // in a partial response
                    rejects.push_back(tok);
                }
            } else if (!tok.at_start || !llama_grammar_match_token(stack_pos, tok.id)) {
                rejects.push_back(tok);
            }
        }
        return rejects;
    }

    llama_grammar_candidates next_candidates;
    next_candidates.reserve(candidates.size());

    for (const auto & tok : candidates) {
        if (*tok.code_points == 0) {
            // reached end of full codepoints in token, reject iff it ended in a partial sequence
            // that cannot satisfy this position in grammar
            if (tok.partial_utf8.n_remain != 0 &&
                    !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                rejects.push_back(tok);
            }
        } else if (llama_grammar_match_char(stack_pos, *tok.code_points).first) {
            next_candidates.push_back({ tok.index, tok.code_points + 1, tok.partial_utf8, tok.id, false });
        } else {
            rejects.push_back(tok);
        }
    }

    const auto * stack_pos_after = llama_grammar_match_char(stack_pos, 0).second;

    // update top of stack to next element, if any
    llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
    if (!llama_grammar_is_end_of_sequence(stack_pos_after)) {
        stack_after.push_back(stack_pos_after);
    }
    llama_grammar_stacks next_stacks;
    llama_grammar_advance_stack(rules, stack_after, next_stacks);

    auto next_rejects = llama_grammar_reject_candidates(rules, next_stacks, next_candidates);
    for (const auto & tok : next_rejects) {
        rejects.push_back({ tok.index, tok.code_points - 1, tok.partial_utf8, tok.id, tok.at_start });
    }

    return rejects;
}

////////////////////

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
        const llama_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index) {
    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Validate that all rule references point to valid rules
    for (size_t i = 0; i < n_rules; i++) {
        for (const auto & elem : vec_rules[i]) {
            if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                if (elem.value >= n_rules || vec_rules[elem.value].empty()) {
                    LLAMA_LOG_ERROR("invalid grammar: rule %zu references undefined rule %u\n", i, elem.value);
                    return nullptr;
                }
            }
        }
    }

    // Check for left recursion
    std::vector<bool> rules_visited(n_rules);
    std::vector<bool> rules_in_progress(n_rules);
    std::vector<bool> rules_nullable;
    llama_grammar_compute_nullable(vec_rules, rules_nullable);
    for (size_t i = 0; i < n_rules; i++) {
        if (rules_visited[i]) {
            continue;
        }
        if (llama_grammar_detect_left_recursion(vec_rules, i, 0, &rules_visited, &rules_in_progress, rules_nullable)) {
            LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu", i);
            return nullptr;
        }
    }

    // loop over alternates of start rule to build initial stacks
    llama_grammar_stacks stacks;
    llama_grammar_stack_set stacks_seen;
    pos = vec_rules[start_rule_index].data();
    do {
        llama_grammar_stack stack;
        if (!llama_grammar_is_end_of_sequence(pos)) {
            // if alternate is nonempty, add to stack
            stack.push_back(pos);
        }
        llama_grammar_advance_stack(vec_rules, stack, stacks, stacks_seen);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return new llama_grammar {
        vocab,
        std::move(vec_rules),
        std::move(stacks),
        /* .partial_utf8 = */             {},
        /* .lazy = */                     false,
        /* .awaiting_trigger = */         false,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        /* .trigger_tokens = */           {},
        /* .trigger_patterns = */         {},
        /* .mask_memos = */               {},
        /* .mask_memo_stamp = */          0,
    };
}

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens) {
    llama_grammar_parser parser(vocab);

    // if there is a grammar, parse it
    // rules will be empty (default) if there are parse errors
    if (!parser.parse(grammar_str) || parser.rules.empty()) {
        LLAMA_LOG_ERROR("failed to parse grammar\n");
        return nullptr;
    }

    // Ensure that the grammar contains the start symbol
    if (parser.symbol_ids.find(grammar_root) == parser.symbol_ids.end()) {
        LLAMA_LOG_ERROR("grammar does not contain a '%s' symbol\n", grammar_root);
        return nullptr;
    }

    std::vector<const llama_grammar_element *> grammar_rules(parser.c_rules());

    const size_t n_rules = grammar_rules.size();
    const size_t start_rule_index = parser.symbol_ids.at(grammar_root);

    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = grammar_rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Check for left recursion
    std::vector<bool> rules_visited(n_rules);
    std::vector<bool> rules_in_progress(n_rules);
    std::vector<bool> rules_nullable;
    llama_grammar_compute_nullable(vec_rules, rules_nullable);
    for (size_t i = 0; i < n_rules; i++) {
        if (rules_visited[i]) {
            continue;
        }
        if (llama_grammar_detect_left_recursion(vec_rules, i, 0, &rules_visited, &rules_in_progress, rules_nullable)) {
            LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
            return nullptr;
        }
    }

    // loop over alternates of start rule to build initial stacks
    llama_grammar_stacks stacks;
    llama_grammar_stack_set stacks_seen;
    pos = vec_rules[start_rule_index].data();
    do {
        llama_grammar_stack stack;
        if (!llama_grammar_is_end_of_sequence(pos)) {
            // if alternate is nonempty, add to stack
            stack.push_back(pos);
        }
        llama_grammar_advance_stack(vec_rules, stack, stacks, stacks_seen);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    std::vector<llama_token>    vec_trigger_tokens;
    std::vector<llama_grammar_trigger_pattern> vec_trigger_patterns;
    for (size_t i = 0; i < num_trigger_tokens; i++) {
        GGML_ASSERT(trigger_tokens != nullptr);
        vec_trigger_tokens.push_back(trigger_tokens[i]);
    }
    for (size_t i = 0; i < num_trigger_patterns; i++) {
        GGML_ASSERT(trigger_patterns != nullptr);
        auto & trigger = vec_trigger_patterns.emplace_back();
        trigger.pattern = trigger_patterns[i];
        trigger.regex = std::regex(trigger.pattern);
    }

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return new llama_grammar {
        vocab,
        std::move(vec_rules),
        std::move(stacks),
        /* .partial_utf8 = */             {},
        /* .lazy = */                     lazy,
        /* .awaiting_trigger = */         lazy,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        std::move(vec_trigger_tokens),
        std::move(vec_trigger_patterns),
        /* .mask_memos = */               {},
        /* .mask_memo_stamp = */          0,
    };
}

void llama_grammar_free_impl(struct llama_grammar * grammar) {
    if (grammar == nullptr) {
        return;
    }

    delete grammar;
}

struct llama_grammar * llama_grammar_clone_impl(const struct llama_grammar & grammar) {
    auto * result = new llama_grammar {
        grammar.vocab,
        grammar.rules,
        grammar.stacks,
        grammar.partial_utf8,
        grammar.lazy,
        grammar.awaiting_trigger,
        grammar.trigger_buffer,
        grammar.trigger_buffer_positions,
        grammar.trigger_tokens,
        grammar.trigger_patterns,
        grammar.mask_memos,
        grammar.mask_memo_stamp,
    };

    // redirect elements in stacks to point to new rules
    for (size_t is = 0; is < result->stacks.size(); is++) {
        for (size_t ie = 0; ie < result->stacks[is].size(); ie++) {
            for (size_t ir0 = 0; ir0 < grammar.rules.size(); ir0++) {
                for (size_t ir1 = 0; ir1 < grammar.rules[ir0].size(); ir1++) {
                    if (grammar.stacks[is][ie] == &grammar.rules[ir0][ir1]) {
                        result->stacks[is][ie] =  &result->rules[ir0][ir1];
                    }
                }
            }
        }
    }

    return result;
}

void llama_grammar_apply_impl(const struct llama_grammar & grammar, llama_token_data_array * cur_p) {
    GGML_ASSERT(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    bool allow_eog = false;
    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            allow_eog = true;
            break;
        }
    }

    std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> candidates_decoded;
    candidates_decoded.reserve(cur_p->size);

    llama_grammar_candidates candidates_grammar;
    candidates_grammar.reserve(cur_p->size);

    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id      = cur_p->data[i].id;
        const std::string & piece = grammar.vocab->token_to_piece(id);

        if (grammar.vocab->is_eog(id)) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
        } else if (piece.empty() || piece[0] == 0) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            candidates_decoded.push_back(decode_utf8(piece, grammar.partial_utf8));
            candidates_grammar.push_back({ i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id });
        }
    }

    const auto rejects = llama_grammar_reject_candidates(grammar.rules, grammar.stacks, candidates_grammar);
    for (const auto & reject : rejects) {
        cur_p->data[reject.index].logit = -INFINITY;
    }
}

void llama_grammar_accept_impl(struct llama_grammar & grammar, llama_token token) {
    GGML_ASSERT(grammar.vocab != nullptr);

    const auto & piece = grammar.vocab->token_to_piece(token);

    if (grammar.awaiting_trigger) {
        if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) != grammar.trigger_tokens.end()) {
            grammar.awaiting_trigger = false;
            grammar.trigger_buffer.clear();
            llama_grammar_accept_token(grammar, token, piece);
            LLAMA_LOG_DEBUG("Grammar triggered on token %u (`%s`)", token, piece.c_str());
            return;
        } else {
            auto position = std::make_pair(grammar.trigger_buffer.size(), grammar.trigger_buffer.size() + piece.size());
            grammar.trigger_buffer_positions.push_back(std::make_pair(token, position));
            grammar.trigger_buffer += piece;

            for (const auto & trigger_pattern : grammar.trigger_patterns) {
                auto start = trigger_pattern.find(grammar.trigger_buffer);
                if (start != std::string::npos) {
                    grammar.awaiting_trigger = false;

                    // replay tokens that overlap with [start, end)
                    for (const auto & [tok, tok_pos] : grammar.trigger_buffer_positions) {
                        auto [tok_start, tok_end] = tok_pos;
                        if (tok_end <= start) {
                            continue;
                        }

                        size_t piece_start = (tok_start < start) ? start : tok_start; // allow for partial token pieces
                        size_t piece_len = tok_end - piece_start;
                        auto tok_piece = grammar.trigger_buffer.substr(piece_start, piece_len);
                        llama_grammar_accept_token(grammar, tok, tok_piece);
                    }

                    auto constrained_str = grammar.trigger_buffer.substr(start);
                    grammar.trigger_buffer.clear();
                    grammar.trigger_buffer_positions.clear();
                    LLAMA_LOG_DEBUG("Grammar triggered on regex: '%s'\n", constrained_str.c_str());
                    return;
                }
            }
            LLAMA_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
            return;
        }
    }

    if (grammar.vocab->is_eog(token)) {
        for (const auto & stack : grammar.stacks) {
            if (stack.empty()) {
                return;
            }
        }
        GGML_ABORT("fatal error");
    }

    llama_grammar_accept_token(grammar, token, piece);
}

void llama_grammar_accept_str(struct llama_grammar & grammar, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto   decoded     = decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
        llama_grammar_accept(&grammar, *it);
    }

    grammar.partial_utf8 = decoded.second;
    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece);
    }
}

void llama_grammar_accept_token(struct llama_grammar & grammar, llama_token token, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto   decoded     = decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    // a piece that is not valid UTF-8 (given the pending partial state) is rejected by every
    // stack, token-id rules included, so apply_impl, the fast mask and accept agree. Throw before
    // touching the grammar so the caller's state stays intact.
    if (decoded.second.n_remain < 0) {
        throw std::runtime_error("Unexpected invalid UTF-8 in token piece (" + std::to_string(token) + ")");
    }

    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar.stacks.size());
    llama_grammar_stack_set stacks_new_seen;

    // Advance all character paths together, deduplicating terminal outputs for each code point.
    // Whole-token matches bypass this loop and join only at the final token boundary.
    llama_grammar_stacks chars;
    for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
        const auto & current = it == code_points.begin() ? grammar.stacks : chars;
        llama_grammar_stacks next;
        llama_grammar_stack_set seen;
        const bool last = it + 1 == end;
        for (const auto & stack : current) {
            llama_grammar_accept_chr(grammar, stack, *it, last ? stacks_new : next, last ? stacks_new_seen : seen);
        }
        if (last || next.empty()) {
            break;
        }
        chars = std::move(next);
    }

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            continue;
        }

        const llama_grammar_element * pos = stack.back();

        if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
            if (llama_grammar_match_token(pos, token)) {
                llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    new_stack.push_back(pos + 1);
                }
                llama_grammar_advance_stack(grammar.rules, new_stack, stacks_new, stacks_new_seen);
            }
        }
    }
    // Carry incomplete character paths only after expansion: they are not evidence that a
    // rule was entered during this batch.
    if (code_points.size() == 1) {
        for (const auto & stack : grammar.stacks) {
            if (!stack.empty() && stack.back()->type != LLAMA_GRETYPE_TOKEN &&
                    stack.back()->type != LLAMA_GRETYPE_TOKEN_NOT && stacks_new_seen.insert(stack).second) {
                if (stacks_new_seen.size() > MAX_GRAMMAR_STACKS) {
                    throw std::runtime_error("grammar stack expansion exceeds the maximum number of stacks");
                }
                stacks_new.emplace_back(stack);
            }
        }
    }

    grammar.stacks = std::move(stacks_new);
    grammar.partial_utf8 = decoded.second;

    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece + " (" + std::to_string(token) + ")");
    }
}

//
// QFFL (FL2): public C-ABI grammar API (declarations in include/llama.h)
//
// Thin wrappers around the internal implementation above. They never let exceptions or aborts cross
// the ABI boundary:
//   - llama_grammar_init            -> nullptr on any error (parse, missing root, left recursion)
//   - llama_grammar_accept_token_id -> false on an invalid token; EOG is checked here because
//                                      llama_grammar_accept_impl GGML_ABORTs on an EOG that does not
//                                      complete the grammar
//   - llama_grammar_mask            -> false on error; writes the allowed-token bitset directly
//
// llama_grammar_mask avoids re-decoding every vocab piece on every call (upstream apply_impl decodes
// each piece into a fresh std::vector, ~15 ms per full-vocab pass on the 248k-token Qwen vocab), in
// three layers, each a provable no-op relative to the upstream pass:
//
//   1. per-vocab decode cache: the decoded code points of a piece depend only on the piece and on
//      the pending partial-UTF-8 state it starts from, so the clean-start decodes are cached once
//      per vocab (llama_grammar_piece_cache) and reused whenever the grammar is not mid-codepoint.
//      A grammar whose previous token ended inside a multi-byte UTF-8 sequence decodes every piece
//      against its own pending state, exactly like apply_impl.
//   2. closure over self-looping stacks: a stack that is reachable from itself after consuming one
//      character certifies every token whose code points all pass its char test (the walk can keep
//      re-entering that stack, so length does not matter); those tokens skip the walk. Inside
//      thinking content or JSON string content this is nearly the whole vocabulary, and a per-piece
//      containment bitmask answers it without touching the code points at all.
//   3. prefix-sharing walk: everything the closure cannot decide is judged by a trie walk over the
//      sorted pieces (llama_grammar_walk). It mirrors llama_grammar_reject_candidates exactly --
//      a piece is allowed iff some stack accepts it, with the same char / partial-char / token /
//      end-of-piece tests and the same advance_stack step -- but visits each distinct code point
//      prefix once, so rejected families are skipped wholesale instead of being re-derived per
//      candidate, and no per-level candidate vectors are rebuilt.
//
// On top of the three layers, finished masks are memoized per grammar keyed by the full grammar
// state (llama_grammar::mask_memos): a grammar inside a self-looping rule returns to the same
// (stacks, partial_utf8) state after most accepted tokens, so consecutive calls are served from
// the memo. Only a grammar that is mid-codepoint (transient, while one character is split across
// two tokens) still runs the unchanged upstream llama_grammar_reject_candidates on per-call
// decodes, so the result is bit-for-bit what apply_impl would produce in every state.
//

// a prefix-trie node over the sorted piece positions: children are
// trie_children[first_child .. first_child + n_children); the subtree covers sorted positions
// [pos_lo, pos_hi); and because the 0 terminator sorts below every real code point, the pieces
// whose code points end at this node are exactly the first end_count positions of that range
struct llama_grammar_trie_node {
    uint32_t first_child = 0;
    uint32_t n_children  = 0;
    uint32_t pos_lo      = 0;
    uint32_t pos_hi      = 0;
    uint32_t end_count   = 0;
};

struct llama_grammar_trie_child {
    uint32_t cp   = 0;
    uint32_t node = 0;
};

// Per-vocab cache of the clean-start (partial_utf8 == {0, 0}) decoded token pieces.
//
// The cache is filled under a mutex and is immutable afterwards, so concurrent readers are safe. It
// is keyed by vocab pointer and validated against the vocab's token count on every lookup; the
// server loads one vocab per model at startup and keeps it for the process lifetime, so a
// freed-and-reallocated vocab is not a practical concern (same address + same size + different
// pieces would go undetected).
//
// The kind-0 pieces are indexed two ways, both built from the lexicographic sort of the pieces'
// decoded code point sequences (terminator included), so all pieces sharing a code point prefix
// are contiguous:
//
//   - by sorted position (cps_start / sorted_ids / partials / contains / arena);
//   - as a prefix trie (trie_nodes / trie_children) whose node subtrees cover contiguous position
//     ranges, so llama_grammar_mask_walk visits each distinct prefix once and skips rejected
//     subtrees wholesale.
//
// `contains` is a per-piece membership mask over llama_grammar_contains_single /
// llama_grammar_contains_range: it lets the mask certify a piece against a self-looping [^...]
// stack whose excluded code points the tables cover, without touching the piece's code points.
struct llama_grammar_piece_cache {
    uint32_t n_tokens = 0;

    // by token id: 0 = regular piece, 1 = EOG token, 2 = empty piece or piece starting with NUL
    // (never a candidate; same classification order as apply_impl), 3 = piece that is not valid
    // UTF-8 from a clean start (decode_utf8 returns its invalid marker, a single 0 code point
    // with n_remain == -1, which every stack rejects at level 0)
    std::vector<uint8_t>     kind;
    std::vector<llama_token> eog_ids;   // kind 1, cached for the mask's EOG handling
    std::vector<uint32_t>    pos_by_id; // by id: sorted position of a kind-0 piece (fallback path)

    // by sorted position (kind-0 pieces only):
    std::vector<uint32_t>           cps_start;  // offset of the piece's code points in arena
    std::vector<uint32_t>           sorted_ids; // token id
    std::vector<llama_partial_utf8> partials;   // trailing partial UTF-8 state after the piece
    std::vector<uint16_t>           contains;   // mask over the contains tables below
    std::vector<uint32_t>           arena;      // decoded code point sequences, each 0-terminated

    // prefix trie over the sorted positions (see above)
    std::vector<llama_grammar_trie_node>  trie_nodes;
    std::vector<llama_grammar_trie_child> trie_children;
};

// the code points whose presence in a piece is cached per piece: the values (and ranges) that
// show up as exclusions in self-looping rules of real grammars -- whitespace, quotes, slash,
// angle bracket, backslash, and the control/Delete ranges the JSON string-content class excludes.
// contains bit i (i < 8) set: the piece contains llama_grammar_contains_single[i]; bit 8: it
// contains some code point in [0, 31]; bit 9: it contains 127
static const uint32_t llama_grammar_contains_single[8] = { 9, 10, 13, 32, 34, 47, 60, 92 };
static const std::pair<uint32_t, uint32_t> llama_grammar_contains_range[2] = { { 0, 31 }, { 127, 127 } };

// QFFL: the cache lives in the vocab itself (llama_vocab::grammar_piece_cache), so it dies with
// the vocab instead of outliving it under a recycled address; the mutex below serializes lookups
// and fills across threads (one global mutex is enough: fills are rare and hold no other locks).
static std::mutex llama_grammar_piece_cache_mutex;

static std::shared_ptr<const llama_grammar_piece_cache> llama_grammar_get_piece_cache(const llama_vocab * vocab, uint32_t n_tokens) {
    {
        std::lock_guard<std::mutex> lock(llama_grammar_piece_cache_mutex);
        const auto existing = vocab->grammar_piece_cache;
        if (existing && existing->n_tokens == n_tokens) {
            return existing;
        }
    }

    // fill under the lock so concurrent grammars on the same vocab don't duplicate the work;
    // the first call after startup pays for touching every piece once
    std::lock_guard<std::mutex> lock(llama_grammar_piece_cache_mutex);

    const auto existing = vocab->grammar_piece_cache;
    if (existing && existing->n_tokens == n_tokens) {
        return existing;
    }

    auto cache = std::make_shared<llama_grammar_piece_cache>();
    cache->n_tokens    = n_tokens;
    cache->kind       .resize(n_tokens, 0);
    cache->pos_by_id  .resize(n_tokens, 0);

    // first pass: classify every token and lay the kind-0 decodes out by id
    std::vector<uint32_t>           arena_by_id;
    std::vector<uint32_t>           cps_start_by_id(n_tokens, 0);
    std::vector<llama_partial_utf8> partials_by_id(n_tokens, llama_partial_utf8{ 0, 0 });
    for (uint32_t id = 0; id < n_tokens; id++) {
        if (vocab->is_eog(id)) {
            cache->kind[id] = 1;
            cache->eog_ids.push_back(llama_token(id));
            continue;
        }
        const std::string & piece = vocab->token_to_piece(id);
        if (piece.empty() || piece[0] == 0) {
            cache->kind[id] = 2;
            continue;
        }
        auto decoded = decode_utf8(piece, llama_partial_utf8{ 0, 0 });
        if (decoded.second.n_remain == -1) {
            cache->kind[id] = 3;
            continue;
        }
        cps_start_by_id[id] = static_cast<uint32_t>(arena_by_id.size());
        partials_by_id[id]  = decoded.second;
        arena_by_id.insert(arena_by_id.end(), decoded.first.begin(), decoded.first.end());
    }

    // second pass: sort the kind-0 pieces lexicographically by code point sequence and emit the
    // sorted layout (prefix-sharing walk order)
    std::vector<uint32_t> order;
    order.reserve(arena_by_id.size());
    for (uint32_t id = 0; id < n_tokens; id++) {
        if (cache->kind[id] == 0) {
            order.push_back(id);
        }
    }
    const auto cps_less = [&arena_by_id, &cps_start_by_id](uint32_t a, uint32_t b) {
        const uint32_t * pa = arena_by_id.data() + cps_start_by_id[a];
        const uint32_t * pb = arena_by_id.data() + cps_start_by_id[b];
        while (*pa != 0 && *pa == *pb) {
            pa++;
            pb++;
        }
        return *pa < *pb;
    };
    std::sort(order.begin(), order.end(), cps_less);

    const size_t n_sorted = order.size();
    cache->cps_start .resize(n_sorted);
    cache->sorted_ids.resize(n_sorted);
    cache->partials  .resize(n_sorted);
    cache->contains  .resize(n_sorted);
    cache->arena     .reserve(arena_by_id.size());
    for (size_t i = 0; i < n_sorted; i++) {
        const uint32_t id = order[i];
        cache->pos_by_id[id]  = uint32_t(i);
        cache->cps_start[i]   = static_cast<uint32_t>(cache->arena.size());
        cache->sorted_ids[i]  = id;
        cache->partials[i]    = partials_by_id[id];
        uint16_t mask = 0;
        for (const uint32_t * cp = arena_by_id.data() + cps_start_by_id[id]; *cp != 0; cp++) {
            if (*cp < 32) {
                mask |= 0x100u; // some code point in [0, 31]
            }
            if (*cp == 127) {
                mask |= 0x200u; // 127
            }
            for (size_t k = 0; k < 8; k++) {
                if (*cp == llama_grammar_contains_single[k]) {
                    mask |= uint16_t(1u << k);
                    break;
                }
            }
            cache->arena.push_back(*cp);
        }
        cache->contains[i] = mask;
        cache->arena.push_back(0);
    }

    // third pass: build the prefix trie by walking the sorted positions in order. In sorted order
    // the code points a piece shares with the previous piece are the most it shares with any
    // earlier piece, so a node's subtree is exactly the run of positions between the first piece
    // that reaches it and the first piece that diverges above it; and because a piece that ends
    // at a node sorts before any piece that continues through it, ends always arrive while the
    // node has no children, which is what makes [pos_lo, pos_lo + end_count) the end list.
    struct tmp_node {
        uint32_t                                   pos_lo    = 0;
        uint32_t                                   pos_hi    = 0;
        uint32_t                                   end_count = 0;
        std::vector<std::pair<uint32_t, uint32_t>> children; // (code point, node index)
    };
    std::vector<tmp_node> tmp(1); // root = 0, covers all positions
    tmp[0].pos_lo = 0;

    std::vector<uint32_t> path = { 0 }; // path[d]: trie node after consuming d code points
    const uint32_t * prev      = nullptr;
    size_t           prev_len  = 0;
    for (uint32_t i = 0; i < uint32_t(n_sorted); i++) {
        const uint32_t * cps = cache->arena.data() + cache->cps_start[i];
        size_t len = 0;
        while (cps[len] != 0) {
            len++;
        }

        size_t k = 0;
        if (prev) {
            while (k < len && k < prev_len && cps[k] == prev[k]) {
                k++;
            }
            // close the previous piece's nodes below the shared prefix: this piece is the first
            // one outside their subtrees
            for (size_t d = prev_len; d > k; d--) {
                tmp[path[d]].pos_hi = i;
            }
        }

        if (len == k) {
            // the piece ends at an existing node (duplicated code point sequence, or a piece
            // truncated by a mid-piece NUL, or a zero-code-point piece at the root)
            tmp[path[k]].end_count++;
        } else {
            // extend the trie with new nodes for cps[k .. len)
            uint32_t cur = path[k];
            for (size_t d = k; d < len; d++) {
                tmp.emplace_back();
                const uint32_t node = uint32_t(tmp.size() - 1);
                tmp[node].pos_lo = i;
                tmp[cur].children.push_back({ cps[d], node });
                cur = node;
                if (path.size() > d + 1) {
                    path[d + 1] = node;
                } else {
                    path.push_back(node);
                }
            }
            tmp[cur].end_count = 1;
        }
        path.resize(len + 1);

        prev     = cps;
        prev_len = len;
    }
    for (size_t d = path.size(); d > 0; d--) {
        if (tmp[path[d - 1]].pos_hi == 0) {
            tmp[path[d - 1]].pos_hi = uint32_t(n_sorted);
        }
    }
    tmp[0].pos_hi = uint32_t(n_sorted);

    // flatten the per-node child lists into the two contiguous arrays the walk iterates
    size_t total_children = 0;
    for (const auto & n : tmp) {
        total_children += n.children.size();
    }
    cache->trie_nodes.resize(tmp.size());
    cache->trie_children.resize(total_children);
    size_t next_child = 0;
    for (size_t ni = 0; ni < tmp.size(); ni++) {
        cache->trie_nodes[ni].first_child = uint32_t(next_child);
        cache->trie_nodes[ni].n_children  = uint32_t(tmp[ni].children.size());
        cache->trie_nodes[ni].pos_lo      = tmp[ni].pos_lo;
        cache->trie_nodes[ni].pos_hi      = tmp[ni].pos_hi;
        cache->trie_nodes[ni].end_count   = tmp[ni].end_count;
        for (const auto & ch : tmp[ni].children) {
            cache->trie_children[next_child++] = { ch.first, ch.second };
        }
    }

    vocab->grammar_piece_cache = std::move(cache);
    return vocab->grammar_piece_cache;
}

//
// QFFL (FL2): llama_grammar_mask fast-path helpers
//

// the set of code points accepted by the char element at the top of a stack: a structural mirror
// of llama_grammar_match_char's alternation-chain walk, so contains() answers exactly what
// match_char(pos, cp).first answers for that stack top
struct llama_grammar_cp_set {
    bool                                       full       = false; // a CHAR_ANY in the chain accepts every cp
    bool                                       complement = false; // CHAR_NOT top: accept outside the intervals
    std::vector<std::pair<uint32_t, uint32_t>> intervals;         // chain elements as [lo, hi], pre-complement

    bool contains(uint32_t cp) const {
        if (full) {
            return true;
        }
        bool found = false;
        for (const auto & interval : intervals) {
            if (interval.first <= cp && cp <= interval.second) {
                found = true;
                break;
            }
        }
        return found != complement;
    }
};

static llama_grammar_cp_set llama_grammar_cp_set_from_pos(const llama_grammar_element * pos) {
    llama_grammar_cp_set set;
    set.complement = pos->type == LLAMA_GRETYPE_CHAR_NOT;

    // the same walk as llama_grammar_match_char
    const llama_grammar_element * p = pos;
    do {
        if (p[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            set.intervals.push_back({ p->value, p[1].value });
            p += 2;
        } else if (p->type == LLAMA_GRETYPE_CHAR_ANY) {
            set.full = true;
            p += 1;
        } else {
            set.intervals.push_back({ p->value, p->value });
            p += 1;
        }
    } while (p->type == LLAMA_GRETYPE_CHAR_ALT);

    return set;
}

// true iff the stack is reachable from itself after consuming one character: advance the stack the
// same way llama_grammar_reject_candidates_for_stack does, and if the original stack is among the
// results, then a piece whose every code point passes this stack top's char test is accepted by
// this stack however long it is (the walk can re-enter the same stack after each code point, and
// the end-of-piece test it faces there is this same stack top's)
static bool llama_grammar_stack_self_loop(const llama_grammar_rules & rules, const llama_grammar_stack & stack) {
    const llama_grammar_element * stack_pos = stack.back();

    const auto * stack_pos_after = llama_grammar_match_char(stack_pos, 0).second;

    // update top of stack to next element, if any (same as reject_candidates_for_stack)
    llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
    if (!llama_grammar_is_end_of_sequence(stack_pos_after)) {
        stack_after.push_back(stack_pos_after);
    }
    llama_grammar_stacks next_stacks;
    llama_grammar_advance_stack(rules, stack_after, next_stacks);

    for (const auto & next_stack : next_stacks) {
        if (next_stack == stack) {
            return true;
        }
    }
    return false;
}

// QFFL: the prefix-sharing grammar walk. It answers, for every piece in the per-vocab cache,
// exactly what llama_grammar_reject_candidates answers: a piece is allowed iff some stack in the
// starting set accepts it, where a stack accepts a piece when
//   - the piece's code points are exhausted at this node: its trailing partial is empty (every
//     stack shape accepts that), or the stack is char-topped and the pending bytes could still
//     satisfy the char test (match_partial_char; empty and token-topped stacks reject a partial), or
//   - the stack is token-topped and the token id matches (match_token; a token match consumes the
//     whole remaining piece at once, regardless of its code points), or
//   - the stack is char-topped, the piece's next code point passes the char test (match_char),
//     and some stack in the advanced set (advance_stack of the stack advanced past the char
//     chain -- the advanced set is independent of which code point matched) accepts the rest.
// An empty stack rejects any piece that still has code points. The fused walk keeps, at each trie
// node, the set of stacks reachable from some starting stack through the node's prefix; fusing is
// sound because acceptance is an existential over the starting stacks and distributes over the
// prefix decomposition of a piece.
// Above this width, materializing a separate nullable suffix for every stack can cost
// quadratic space. Instead accumulate distinct terminal outputs per trie edge, as in accept.
static constexpr size_t grammar_walk_batch_threshold = 32;

struct llama_grammar_walk_ctx {
    const llama_grammar_rules       & rules;
    const llama_grammar_piece_cache & cache;
    uint32_t                        * words;

    // Per-walk memo for narrow sets. References stay valid while the map grows.
    std::map<llama_grammar_stack, llama_grammar_stacks, llama_grammar_stack_less> next_cache;

    // freelist of stack-pointer sets for the DFS (the depth-first recursion holds at most one
    // set per level alive, so the pool stays small and steady state allocates nothing); a deque
    // so references stay valid while it grows
    std::deque<std::vector<const llama_grammar_stack *>> set_pool;
    std::vector<size_t>                                  set_free;

    // when non-null, only the pieces at these sorted positions still need a verdict from the
    // walk (the others were certified allowed by a self-looping stack and already have their
    // bits set); a subtree with no pending position is skipped -- unless a token-topped stack is
    // live, whose id-based acceptance the certify pass does not cover
    const std::vector<uint32_t> * pending = nullptr;

    llama_grammar_walk_ctx(const llama_grammar_rules & r, const llama_grammar_piece_cache & c, uint32_t * w)
        : rules(r), cache(c), words(w) {}

    void set_bit(llama_token id) {
        words[size_t(id) >> 5] |= (1u << (size_t(id) & 31));
    }

    size_t set_acquire() {
        if (!set_free.empty()) {
            const size_t idx = set_free.back();
            set_free.pop_back();
            set_pool[idx].clear();
            return idx;
        }
        set_pool.emplace_back();
        return set_pool.size() - 1;
    }

    void set_release(size_t idx) {
        set_free.push_back(idx);
    }
};

// the advanced stack set for a char-topped stack: the same advance llama_grammar_reject_candidates_
// for_stack makes (past the char alternation chain, then expand rule references). The result does
// not depend on which code point matched, so it is memoized per stack for the whole walk.
static const llama_grammar_stacks & llama_grammar_walk_next(
        llama_grammar_walk_ctx & ctx, const llama_grammar_stack & stack) {
    auto entry = ctx.next_cache.try_emplace(stack);
    if (entry.second) {
        const auto * after = llama_grammar_match_char(stack.back(), 0).second;
        llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
        if (!llama_grammar_is_end_of_sequence(after)) {
            stack_after.push_back(after);
        }
        llama_grammar_advance_stack(ctx.rules, stack_after, entry.first->second);
    }
    return entry.first->second;
}

// set the bit of every piece in a trie subtree whose token id matches the token element (a
// token-topped stack accepts a piece on id alone). Only called on the children of the node whose
// stack set holds the token top: pieces that end at that node itself take the exhausted-piece
// test instead.
static void llama_grammar_walk_token_sweep(llama_grammar_walk_ctx & ctx, uint32_t node, const llama_grammar_element * pos) {
    const auto & n = ctx.cache.trie_nodes[node];

    for (uint32_t p = n.pos_lo; p < n.pos_lo + n.end_count; p++) {
        if (llama_grammar_match_token(pos, llama_token(ctx.cache.sorted_ids[p]))) {
            ctx.set_bit(llama_token(ctx.cache.sorted_ids[p]));
        }
    }
    for (uint32_t ci = n.first_child; ci < n.first_child + n.n_children; ci++) {
        llama_grammar_walk_token_sweep(ctx, ctx.cache.trie_children[ci].node, pos);
    }
}

static bool llama_grammar_stack_top_is_token(const llama_grammar_stack * s) {
    return !s->empty() &&
        (s->back()->type == LLAMA_GRETYPE_TOKEN || s->back()->type == LLAMA_GRETYPE_TOKEN_NOT);
}

static void llama_grammar_walk(llama_grammar_walk_ctx & ctx, uint32_t node,
        const std::vector<const llama_grammar_stack *> & stacks, bool token_boundary) {
    const auto & n = ctx.cache.trie_nodes[node];

    // pieces whose code points end at this node take the exhausted-piece test
    for (uint32_t p = n.pos_lo; p < n.pos_lo + n.end_count; p++) {
        const llama_partial_utf8 & partial = ctx.cache.partials[p];
        const llama_token           tok_id = llama_token(ctx.cache.sorted_ids[p]);
        if (partial.n_remain == 0) {
            // every stack shape accepts an exhausted, complete piece, except that a token rule
            // at the token boundary only accepts tokens whose id it matches
            bool accepted = false;
            for (const auto * s : stacks) {
                if (s->empty()) {
                    accepted = true;
                } else {
                    const llama_grammar_element * top = s->back();
                    if (!token_boundary ||
                            (top->type != LLAMA_GRETYPE_TOKEN && top->type != LLAMA_GRETYPE_TOKEN_NOT) ||
                            llama_grammar_match_token(top, tok_id)) {
                        accepted = true;
                    }
                }
                if (accepted) {
                    break;
                }
            }
            if (accepted) {
                ctx.set_bit(tok_id);
            }
            continue;
        }
        // a piece that ends mid-code point is accepted by a token-topped stack at the token
        // boundary whose token id matches, or by a char-topped stack whose char test the pending
        // bytes could still satisfy
        for (const auto * s : stacks) {
            if (!s->empty()) {
                const llama_grammar_element * top = s->back();
                if (token_boundary &&
                        (top->type == LLAMA_GRETYPE_TOKEN || top->type == LLAMA_GRETYPE_TOKEN_NOT) &&
                        llama_grammar_match_token(top, tok_id)) {
                    ctx.set_bit(tok_id);
                    break;
                }
                if ((top->type == LLAMA_GRETYPE_CHAR || top->type == LLAMA_GRETYPE_CHAR_NOT ||
                        top->type == LLAMA_GRETYPE_CHAR_ANY) &&
                        llama_grammar_match_partial_char(top, partial)) {
                    ctx.set_bit(tok_id);
                    break;
                }
            }
        }
    }

    // token-topped stacks judge pieces by token id alone, per piece -- only at a token boundary
    // (the start of the piece); a token top reached after char consumption rejects leftover chars
    bool token_tops = false;
    if (token_boundary) {
        for (const auto * s : stacks) {
            if (llama_grammar_stack_top_is_token(s)) {
                token_tops = true;
                break;
            }
        }
    }

    for (uint32_t ci = n.first_child; ci < n.first_child + n.n_children; ci++) {
        const auto & ch    = ctx.cache.trie_children[ci];
        const uint32_t child = ch.node;

        if (token_tops) {
            for (const auto * s : stacks) {
                if (llama_grammar_stack_top_is_token(s)) {
                    llama_grammar_walk_token_sweep(ctx, child, s->back());
                }
            }
        } else if (ctx.pending) {
            // every piece under the child already has its verdict (certified allowed, bit set):
            // skip the subtree
            const auto & cn = ctx.cache.trie_nodes[child];
            const auto it = std::lower_bound(ctx.pending->begin(), ctx.pending->end(), cn.pos_lo);
            if (it == ctx.pending->end() || *it >= cn.pos_hi) {
                continue;
            }
        }

        // char-topped stacks advance through the child's code point
        const size_t next_idx = ctx.set_acquire();
        auto & next = ctx.set_pool[next_idx];
        llama_grammar_stacks batch;
        llama_grammar_stack_set outputs;
        for (const auto * s : stacks) {
            if (s->empty()) {
                continue; // an empty stack rejects any piece with more code points
            }
            const llama_grammar_element * top = s->back();
            if (top->type == LLAMA_GRETYPE_TOKEN || top->type == LLAMA_GRETYPE_TOKEN_NOT) {
                continue; // handled by the token sweep above
            }
            const auto match = llama_grammar_match_char(top, ch.cp);
            if (!match.first) {
                continue;
            }
            if (stacks.size() > grammar_walk_batch_threshold) {
                llama_grammar_stack after(s->begin(), s->end() - 1);
                if (!llama_grammar_is_end_of_sequence(match.second)) {
                    after.push_back(match.second);
                }
                llama_grammar_advance_stack(ctx.rules, after, batch, outputs);
            } else {
                for (const auto & t : llama_grammar_walk_next(ctx, *s)) {
                    if (outputs.insert(t).second) {
                        next.push_back(&t);
                    }
                }
            }
        }

        for (const auto & t : batch) {
            next.push_back(&t);
        }
        if (!next.empty()) {
            llama_grammar_walk(ctx, child, next, false);
        }
        ctx.set_release(next_idx);
    }
}

// per-grammar memo of finished masks, keyed by the full grammar state (rules and vocab are
// immutable after init, so (stacks, partial_utf8) is a complete key). Bounded and LRU-evicted.
// A single llama_grammar is driven by a single thread (the server keeps one grammar per slot on
// its own thread), so the mutable members need no lock.
static bool llama_grammar_mask_memo_find(const struct llama_grammar * grammar, uint32_t * words, size_t n_words, size_t n_words_needed) {
    for (auto & memo : grammar->mask_memos) {
        if (memo.partial_utf8.value == grammar->partial_utf8.value &&
                memo.partial_utf8.n_remain == grammar->partial_utf8.n_remain &&
                memo.stacks == grammar->stacks) {
            memo.stamp = ++grammar->mask_memo_stamp;
            std::memcpy(words, memo.words.data(), n_words_needed * sizeof(uint32_t));
            if (n_words > n_words_needed) {
                std::memset(words + n_words_needed, 0, (n_words - n_words_needed) * sizeof(uint32_t));
            }
            return true;
        }
    }
    return false;
}

static void llama_grammar_mask_memo_store(const struct llama_grammar * grammar, const uint32_t * words, size_t n_words_needed) {
    constexpr size_t mask_memo_max = 8;

    auto & memos = grammar->mask_memos;

    llama_grammar::mask_memo * memo = nullptr;
    if (memos.size() < mask_memo_max) {
        memos.emplace_back();
        memo = &memos.back();
    } else {
        size_t lru = 0;
        for (size_t i = 1; i < memos.size(); ++i) {
            if (memos[i].stamp < memos[lru].stamp) {
                lru = i;
            }
        }
        memo = &memos[lru];
    }

    memo->stacks       = grammar->stacks;
    memo->partial_utf8 = grammar->partial_utf8;
    memo->words.assign(words, words + n_words_needed);
    memo->stamp        = ++grammar->mask_memo_stamp;
}

struct llama_grammar * llama_grammar_init(
        const struct llama_vocab * vocab,
        const char * grammar_str,
        const char * grammar_root,
        bool lazy,
        const char ** trigger_patterns,
        size_t num_trigger_patterns,
        const llama_token * trigger_tokens,
        size_t num_trigger_tokens) {
    if (grammar_str == nullptr || grammar_root == nullptr) {
        LLAMA_LOG_ERROR("%s: grammar_str and grammar_root must not be null\n", __func__);
        return nullptr;
    }
    if ((num_trigger_patterns > 0 && trigger_patterns == nullptr) ||
        (num_trigger_tokens  > 0 && trigger_tokens  == nullptr)) {
        LLAMA_LOG_ERROR("%s: trigger arrays must not be null when their counts are non-zero\n", __func__);
        return nullptr;
    }
    try {
        return llama_grammar_init_impl(vocab, grammar_str, grammar_root, lazy,
                trigger_patterns, num_trigger_patterns, trigger_tokens, num_trigger_tokens);
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: grammar init failed: %s\n", __func__, e.what());
        return nullptr;
    } catch (...) {
        LLAMA_LOG_ERROR("%s: grammar init failed: unknown error\n", __func__);
        return nullptr;
    }
}

void llama_grammar_free(struct llama_grammar * grammar) {
    llama_grammar_free_impl(grammar);
}

bool llama_grammar_accept_token_id(struct llama_grammar * grammar, llama_token token) {
    if (grammar == nullptr || grammar->vocab == nullptr) {
        return false;
    }

    const uint32_t n_tokens = grammar->vocab->n_tokens();
    if (token < 0 || static_cast<uint32_t>(token) >= n_tokens) {
        LLAMA_LOG_ERROR("%s: token %d out of range (n_tokens=%u)\n", __func__, token, n_tokens);
        return false;
    }

    try {
        if (grammar->awaiting_trigger) {
            // lazy grammar still waiting for its trigger: upstream buffers the token (EOG included)
            llama_grammar_accept_impl(*grammar, token);
            return true;
        }

        if (grammar->vocab->is_eog(token)) {
            // EOG is valid only when the grammar is complete. llama_grammar_accept_impl would
            // GGML_ABORT on an EOG with no empty stack, so check the stacks here instead; a valid
            // EOG leaves the grammar state unchanged (same as upstream).
            for (const auto & stack : grammar->stacks) {
                if (stack.empty()) {
                    return true;
                }
            }
            LLAMA_LOG_ERROR("%s: EOG token %d rejected: grammar is not complete\n", __func__, token);
            return false;
        }

        llama_grammar_accept_impl(*grammar, token);
        return true;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: token %d rejected: %s\n", __func__, token, e.what());
        return false;
    } catch (...) {
        LLAMA_LOG_ERROR("%s: token %d rejected: unknown error\n", __func__, token);
        return false;
    }
}

bool llama_grammar_mask(const struct llama_grammar * grammar, uint32_t * words, size_t n_words) {
    if (grammar == nullptr || grammar->vocab == nullptr || words == nullptr) {
        return false;
    }

    try {
        const llama_vocab * vocab = grammar->vocab;

        const uint32_t n_tokens       = vocab->n_tokens();
        const size_t   n_words_needed = (size_t(n_tokens) + 31) / 32;
        if (n_words < n_words_needed) {
            LLAMA_LOG_ERROR("%s: n_words=%zu too small: need %zu for %u tokens\n",
                    __func__, n_words, n_words_needed, n_tokens);
            return false;
        }

        // a grammar whose stacks were emptied by a rejected token is dead; the caller should have
        // stopped on the false return of llama_grammar_accept_token_id (reject_candidates would
        // GGML_ASSERT on empty stacks)
        if (grammar->stacks.empty()) {
            LLAMA_LOG_ERROR("%s: grammar has no stacks left (an earlier token was rejected?)\n", __func__);
            return false;
        }

        const auto set_bit = [&words](uint32_t id) {
            words[id >> 5] |= (1u << (id & 31));
        };
        const auto clear_bit = [&words](uint32_t id) {
            words[id >> 5] &= ~(1u << (id & 31));
        };

        if (grammar->awaiting_trigger) {
            // lazy grammar that has not triggered yet constrains nothing (same as apply_impl)
            std::memset(words, 0, n_words * sizeof(uint32_t));
            for (uint32_t id = 0; id < n_tokens; id++) {
                set_bit(id);
            }
            return true;
        }

        // repeated-state short-circuit: inside a self-looping rule (thinking content, JSON string
        // content) the (stacks, partial_utf8) state repeats across consecutive tokens, so the mask
        // for the state is served from the memo instead of recomputed
        if (llama_grammar_mask_memo_find(grammar, words, n_words, n_words_needed)) {
            return true;
        }

        std::memset(words, 0, n_words * sizeof(uint32_t));

        // EOG tokens are allowed only when the grammar is complete (some stack empty)
        bool allow_eog = false;
        for (const auto & stack : grammar->stacks) {
            if (stack.empty()) {
                allow_eog = true;
                break;
            }
        }

        // classification of EOG / empty / NUL-led pieces does not depend on the grammar state
        auto cache = llama_grammar_get_piece_cache(vocab, n_tokens);

        if (allow_eog) {
            for (const auto & id : cache->eog_ids) {
                set_bit(uint32_t(id));
            }
        }

        // the walk handles every stack shape advance_stack can produce (char, char-not,
        // char-any, token, token-not tops, and empty stacks); verify that before relying on it,
        // and fall back to the upstream-shaped pass below if it ever does not hold
        bool walk_safe = true;
        for (const auto & stack : grammar->stacks) {
            if (stack.empty()) {
                continue;
            }
            switch (stack.back()->type) {
                case LLAMA_GRETYPE_CHAR:
                case LLAMA_GRETYPE_CHAR_NOT:
                case LLAMA_GRETYPE_CHAR_ANY:
                case LLAMA_GRETYPE_TOKEN:
                case LLAMA_GRETYPE_TOKEN_NOT:
                    break;
                default:
                    walk_safe = false;
                    break;
            }
            if (!walk_safe) {
                break;
            }
        }

        // find the self-looping char stacks: a stack that is reachable from itself after one
        // character certifies, for any piece whose every code point passes its char test (and
        // whose trailing partial can still satisfy it), that the piece is accepted -- however
        // long the piece is. Byte-tier shortcuts cover the self-loop stacks whose char test the
        // contains tables represent exactly (CHAR_ANY tops, and [^...] classes like [^<],
        // [^"\\], [^\\x7F\\x00-\\x1F]); the remaining self-loop stacks get a per-piece
        // code-point walk instead.
        struct stack_analysis {
            const llama_grammar_element * top;                  // stack.back()
            llama_grammar_cp_set          set;                  // its char test
            bool                          has_shortcut = false; // the byte-tier test applies
            bool                          full         = false; // CHAR_ANY top: everything passes
            uint16_t                      excl_mask    = 0;     // [^...]: bits of the excluded code points
        };
        std::vector<stack_analysis> self_loops;
        self_loops.reserve(grammar->stacks.size());
        for (const auto & stack : grammar->stacks) {
            if (stack.empty()) {
                continue; // nothing to certify with; the walk's base tests cover empty stacks
            }
            const llama_grammar_element * top = stack.back();
            if (top->type != LLAMA_GRETYPE_CHAR && top->type != LLAMA_GRETYPE_CHAR_NOT &&
                    top->type != LLAMA_GRETYPE_CHAR_ANY) {
                continue; // token-topped stacks are handled by the walk's token pass
            }
            // Certification is optional; don't re-expand every suffix before the batched walk.
            if (grammar->stacks.size() > grammar_walk_batch_threshold ||
                    !llama_grammar_stack_self_loop(grammar->rules, stack)) {
                continue;
            }
            stack_analysis sa;
            sa.top = top;
            sa.set = llama_grammar_cp_set_from_pos(top);
            if (sa.set.full) {
                sa.has_shortcut = true;
                sa.full         = true;
            } else if (sa.set.complement) {
                // the [^...] test "no code point of the piece is excluded" is a per-piece
                // bitmask test exactly when every excluded interval is covered by the contains
                // tables (a single code point they list, or a range they contain)
                uint16_t mask = 0;
                bool     repr = true;
                for (const auto & interval : sa.set.intervals) {
                    bool covered = false;
                    if (interval.first == interval.second) {
                        for (size_t k = 0; k < 8; k++) {
                            if (interval.first == llama_grammar_contains_single[k]) {
                                mask    |= uint16_t(1u << k);
                                covered = true;
                                break;
                            }
                        }
                    }
                    if (!covered) {
                        for (size_t r = 0; r < 2; r++) {
                            if (llama_grammar_contains_range[r].first <= interval.first &&
                                    interval.second <= llama_grammar_contains_range[r].second) {
                                mask    |= uint16_t(0x100u << r);
                                covered = true;
                                break;
                            }
                        }
                    }
                    if (!covered) {
                        repr = false;
                        break;
                    }
                }
                if (repr) {
                    sa.has_shortcut = true;
                    sa.excl_mask    = mask;
                }
            }
            self_loops.push_back(std::move(sa));
        }

        // certify a decoded piece (any decode, including the slow path's) via a self-looping
        // stack: if every code point passes the stack top's char test and the trailing
        // partial-UTF-8 state can still satisfy it, the upstream walk would keep the token (the
        // walk can re-enter that stack after each code point, and the end-of-piece test it faces
        // there is the same stack top)
        const auto certify_cps = [&self_loops](const uint32_t * cps, llama_partial_utf8 partial) {
            for (const auto & sa : self_loops) {
                bool passes = sa.set.full;
                if (!passes) {
                    passes = true;
                    for (const uint32_t * cp = cps; *cp != 0; ++cp) {
                        if (!sa.set.contains(*cp)) {
                            passes = false;
                            break;
                        }
                    }
                }
                if (passes && (partial.n_remain == 0 ||
                        llama_grammar_match_partial_char(sa.top, partial))) {
                    return true;
                }
            }
            return false;
        };

        if (grammar->partial_utf8.n_remain == 0 && walk_safe) {
            // fast path: the grammar is not mid-codepoint, so the cached clean-start decodes are
            // exactly what apply_impl would compute for every piece

            // certify pass: set the bits of the pieces a self-looping stack vouches for, and
            // collect the rest as the pending set the walk still has to judge
            std::vector<uint32_t> pending;
            if (!self_loops.empty()) {
                const size_t n_sorted = cache->sorted_ids.size();
                pending.reserve(4096);
                for (uint32_t pos = 0; pos < n_sorted; pos++) {
                    const llama_partial_utf8 & partial = cache->partials[pos];
                    bool certified = false;
                    for (const auto & sa : self_loops) {
                        if (!sa.has_shortcut) {
                            continue; // tried in the second loop below
                        }
                        if (sa.full || (cache->contains[pos] & sa.excl_mask) == 0) {
                            if (partial.n_remain == 0 ||
                                    llama_grammar_match_partial_char(sa.top, partial)) {
                                set_bit(cache->sorted_ids[pos]);
                                certified = true;
                                break;
                            }
                        }
                    }
                    if (!certified) {
                        for (const auto & sa : self_loops) {
                            if (sa.has_shortcut) {
                                continue; // already tried above
                            }
                            bool passes = true;
                            for (const uint32_t * cp = cache->arena.data() + cache->cps_start[pos];
                                    *cp != 0; ++cp) {
                                if (!sa.set.contains(*cp)) {
                                    passes = false;
                                    break;
                                }
                            }
                            if (passes && (partial.n_remain == 0 ||
                                    llama_grammar_match_partial_char(sa.top, partial))) {
                                set_bit(cache->sorted_ids[pos]);
                                certified = true;
                                break;
                            }
                        }
                    }
                    if (!certified) {
                        pending.push_back(pos); // ascending, so it stays sorted for the walk
                    }
                }
            }

            // exact verdict for everything the certify pass could not decide: the prefix-sharing
            // walk over the piece trie. It is bit-for-bit what llama_grammar_reject_candidates
            // answers and only ever sets the bits of accepted pieces, so it composes with the
            // certify pass's already-set bits
            llama_grammar_walk_ctx ctx(grammar->rules, *cache, words);
            ctx.pending = self_loops.empty() ? nullptr : &pending;
            std::vector<const llama_grammar_stack *> root_set;
            root_set.reserve(grammar->stacks.size());
            for (const auto & stack : grammar->stacks) {
                root_set.push_back(&stack);
            }
            llama_grammar_walk(ctx, 0, root_set, true);
        } else if (grammar->partial_utf8.n_remain == 0) {
            // fast path, insurance fallback: some stack shape the walk does not handle. No such
            // shape is known to be producible (advance_stack never leaves a rule reference or an
            // end marker on top of a stack), but if one ever appears this is the upstream reject
            // pass verbatim, on candidates built exactly like apply_impl builds them
            llama_grammar_candidates candidates;
            candidates.reserve(n_tokens);
            for (uint32_t id = 0; id < n_tokens; id++) {
                if (cache->kind[id] != 0) {
                    continue; // EOG handled above; empty/NUL-led and invalid pieces are never allowed
                }
                const uint32_t pos = cache->pos_by_id[id];
                candidates.push_back({ id, cache->arena.data() + cache->cps_start[pos],
                        cache->partials[pos], static_cast<llama_token>(id) });
                set_bit(id); // allowed unless the reject pass below clears it
            }
            const auto rejects = llama_grammar_reject_candidates(grammar->rules, grammar->stacks, candidates);
            for (const auto & reject : rejects) {
                clear_bit(static_cast<uint32_t>(reject.index));
            }
        } else {
            // slow path: the previous token ended inside a multi-byte UTF-8 sequence, so every
            // piece must be decoded against the grammar's pending state (same as apply_impl); it
            // pays the per-call decode cost but only for the steps while the grammar is
            // mid-codepoint. The decoded pieces are certified with the same self-loop stacks and
            // the rest go through the upstream reject pass unchanged.
            llama_grammar_candidates pending;
            pending.reserve(n_tokens);

            // per-call decodes, kept alive because pending points into them
            std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> candidates_decoded;
            candidates_decoded.reserve(n_tokens);

            for (uint32_t id = 0; id < n_tokens; id++) {
                switch (cache->kind[id]) {
                    case 1: // EOG: handled above
                        break;
                    case 2: // empty piece or piece starting with NUL: never allowed
                        break;
                    default: {
                        candidates_decoded.push_back(decode_utf8(vocab->token_to_piece(id), grammar->partial_utf8));
                        const auto & decoded = candidates_decoded.back();
                        if (decoded.second.n_remain == -1) {
                            break; // invalid from this state: rejected in every state
                        }
                        if (!self_loops.empty() && certify_cps(decoded.first.data(), decoded.second)) {
                            set_bit(id);
                            break;
                        }
                        pending.push_back({ id, decoded.first.data(), decoded.second, static_cast<llama_token>(id) });
                        set_bit(id); // allowed unless a pass below clears it
                        break;
                    }
                }
            }
            const auto rejects = llama_grammar_reject_candidates(grammar->rules, grammar->stacks, pending);
            for (const auto & reject : rejects) {
                clear_bit(static_cast<uint32_t>(reject.index));
            }
        }

        llama_grammar_mask_memo_store(grammar, words, n_words_needed);

        return true;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed: %s\n", __func__, e.what());
        return false;
    } catch (...) {
        LLAMA_LOG_ERROR("%s: failed: unknown error\n", __func__);
        return false;
    }
}


