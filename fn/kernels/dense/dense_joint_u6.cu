#define FNFL_DENSE_JOINT_INST
#include "fn/kernels/dense/dense_impl.cuh"

namespace fn::dense::detail {

template bool launch_joint_u<6>(const joint_desc &, int32_t, bool, bool, fset, const stage_steps *, cudaStream_t);
template bool launch_joint_q8f_u<6>(const joint_desc &, int32_t, cudaStream_t);

}  // namespace fn::dense::detail
