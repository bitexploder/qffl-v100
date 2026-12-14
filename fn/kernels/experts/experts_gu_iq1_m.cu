// QFFL-GSQ: routed format IQ1_M gate/up (solo B = 1..5 and cross-user grouped U = 2..8, LR = 2..5)
#include "fn/kernels/experts/experts_gu.cuh"
#include "fn/kernels/experts/experts_group.cuh"

namespace fn::experts::detail {

bool gate_up_iq1_m(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return gate_up_for<fmt::iq1_m>(fg, fu, rows, a, st);
}

bool gate_up_lanes_iq1_m(fmt                        f,
                         fn::dense::fmt             fg,
                         fn::dense::fmt             fu,
                         int32_t                    lanes,
                         int32_t                    rows,
                         const gate_up_lanes_args & a,
                         cudaStream_t               st) {
    if (f != fmt::iq1_m) {
        return false;
    }
    return gate_up_group<fmt::iq1_m>(fg, fu, lanes, rows, a, st);
}

}  // namespace fn::experts::detail
