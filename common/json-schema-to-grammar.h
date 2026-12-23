#pragma once

#include "json-schema.h"
#include "json.h"

#include <functional>
#include <string>

std::string json_schema_to_grammar(const common_json & schema, bool force_gbnf = false);
std::string json_schema_to_grammar(const common_chat_schema_document & schema);

// Strict conversion for request admission: always produces GBNF (never the llguidance passthrough),
// and unsupported constructs (e.g. a `pattern` without a GBNF equivalent) are errors, not warnings
// with a silent "accept any string" fallback. Throws std::invalid_argument on any failure.
std::string json_schema_to_grammar_strict(const common_json & schema);
std::string json_schema_to_grammar_strict(const common_chat_schema_document & schema);

struct common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)>    add_rule;
    std::function<std::string(const std::string &, const common_chat_schema &)> add_schema;
};

struct common_grammar_options {
    bool dotall = false;
};

std::string gbnf_format_literal(const std::string & literal);

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options = {});
