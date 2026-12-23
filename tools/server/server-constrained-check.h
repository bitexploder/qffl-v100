#pragma once

// CPU checks for constrained-output admission (response_format/json_schema/grammar) and the GBNF
// runtime/mask contract. Linked by fnfl-chat-check; never by the server. Prints
// "constrained-check: PASS|FAIL ..." lines and returns its failures.

#include "common.h"
#include "llama.h"
#include "server-common.h"

#include <vector>

struct constrained_check_ctx {
    const llama_vocab *                   vocab;
    const common_params &                 params_base;
    const std::vector<llama_logit_bias> & logit_bias_eog;
    server_chat_params &                  opt;
};

int constrained_check(const constrained_check_ctx & c);
