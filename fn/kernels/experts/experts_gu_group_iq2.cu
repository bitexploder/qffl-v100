// QFFL-GSQ: cross-user grouped gate/up (U = 2..8, LR = 2..5) for IQ2_XXS, IQ2_XS, IQ2_S with Q8_0 shared
#include "fn/kernels/experts/experts_gu.cuh"
#include "fn/kernels/experts/experts_group.cuh"

namespace fn::experts::detail {

bool gate_up_group_iq2(fmt                        f,
                       fn::dense::fmt             fg,
                       fn::dense::fmt             fu,
                       int32_t                    lanes,
                       int32_t                    rows,
                       const gate_up_lanes_args & a,
                       cudaStream_t               st) {
    if (f == fmt::iq2_xxs) {
        return gate_up_group<fmt::iq2_xxs>(fg, fu, lanes, rows, a, st);
    }
    if (f == fmt::iq2_xs) {
        return gate_up_group<fmt::iq2_xs>(fg, fu, lanes, rows, a, st);
    }
    if (f == fmt::iq2_s) {
        return gate_up_group<fmt::iq2_s>(fg, fu, lanes, rows, a, st);
    }
    return false;
}

}  // namespace fn::experts::detail
