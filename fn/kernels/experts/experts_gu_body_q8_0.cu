// QFFL6 6C: routed format Q8_0's family body (gu_q8_0, experts_gu.cuh) and QFFL2 cross-user grouped gate_up
// (gate_up_group<fmt::q8_0>, experts_group.cuh) in its own translation unit so UD-Q4_K_XL's Q4_K / Q5_K TUs stay
// 100% untouched.
#include "fn/kernels/experts/experts_gu.cuh"
#include "fn/kernels/experts/experts_group.cuh"

namespace fn::experts::detail {

bool gate_up_lanes_q8_0(fmt                        f,
                        fn::dense::fmt             fg,
                        fn::dense::fmt             fu,
                        int32_t                    lanes,
                        int32_t                    rows,
                        const gate_up_lanes_args & a,
                        cudaStream_t               st) {
    if (f != fmt::q8_0) {
        return false;
    }
    if (a.group_meta != nullptr && fg == fn::dense::fmt::q8_0 && fu == fn::dense::fmt::q8_0) {
        return gate_up_group<fmt::q8_0>(fg, fu, lanes, rows, a, st);
    }
    return gate_up_lanes_u<gu_q8_0>(f, fg, fu, lanes, rows, a, st);
}

}  // namespace fn::experts::detail
