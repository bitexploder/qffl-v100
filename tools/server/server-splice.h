#pragma once

// BG2: the splice of a slot's generated answers back into a chat prompt that re-renders them. Plain token vectors and
// a caller-supplied comparison, so the walk runs without a model (tools/fnfl-splice-test).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

// an answer the slot generated and still holds: the slot's tokens [start, end); the model ended it with eog, which the
// prompt that re-renders it carries right after it
struct server_answer {
    size_t  start = 0;
    size_t  end   = 0;
    int32_t eog   = -1;
};

// one answer the walk reached: where the prompt left the slot, and whether that answer was spliced
struct server_splice_step {
    size_t index   = 0;  // into the answers
    size_t lcp     = 0;  // the prompt's common prefix with the slot when the walk reached the answer
    size_t n_gen   = 0;  // the answer's generated tokens
    size_t n_ren   = 0;  // the prompt's re-rendered copy (0 when the prompt has no eog after the answer's start)
    bool   spliced = false;
};

// whether the prompt's copy of an answer (ren) is the generated one (gen) in substance
using server_answer_same = std::function<bool(const std::vector<int32_t> & gen, const std::vector<int32_t> & ren)>;

// Issue #4: where a splice moved the prompt's images: an image at or after ORIGINAL prompt cell `at` moves by `delta`.
// Every shift's `at` is recorded in `next`'s original coordinates so multiple splices add cleanly without mis-shifting
// images that sit between two spliced answers.
struct server_splice_shift {
    size_t  index = 0;
    int64_t at    = 0;
    int64_t delta = 0;
};

// Apply all shifts from server_splice_answers() to an original prompt cell index.
inline int64_t server_apply_splice_shifts(int64_t orig_cell, const std::vector<server_splice_shift> & shifts) {
    int64_t move = 0;
    for (const server_splice_shift & sh : shifts) {
        if (orig_cell >= sh.at) {
            move += sh.delta;
        }
    }
    return orig_cell + move;
}

// Verify that every shifted image cell lies inside `out` and still holds `image_tok`.
// Returns -1 when all cells are valid, or the index of the first invalid cell.
inline int64_t server_verify_image_cells(const std::vector<int64_t> & cells,
                                         const std::vector<int32_t> & out,
                                         int32_t                      image_tok) {
    for (size_t i = 0; i < cells.size(); ++i) {
        const int64_t c = cells[i];
        if (c < 0 || c >= static_cast<int64_t>(out.size()) || out[static_cast<size_t>(c)] != image_tok) {
            return static_cast<int64_t>(i);
        }
    }
    return -1;
}

// the slot keeps its first n tokens: drop the answers it no longer holds whole
void server_answers_keep_first(std::vector<server_answer> & answers, size_t n);

// the length of the common prefix of a and b, given that their first `from` tokens are equal
size_t server_common_prefix(const std::vector<int32_t> & a, const std::vector<int32_t> & b, size_t from = 0);

// The prompt `next` with the slot's generated tokens in place of each recorded answer it carries unchanged in
// substance. `answers` are ascending and inside `held`. The walk goes forward while the prompt leaves the slot inside a
// recorded answer (or at its eog); it stops where the prompt extends the slot, differs outside the answers, or carries
// an answer that differs. `steps` gets one entry per answer reached.
std::vector<int32_t> server_splice_answers(const std::vector<int32_t> &       held,
                                           const std::vector<int32_t> &       next,
                                           const std::vector<server_answer> & answers,
                                           const server_answer_same &         same,
                                           std::vector<server_splice_step> &  steps,
                                           std::vector<server_splice_shift> * shifts = nullptr);
