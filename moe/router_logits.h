#pragma once

#include <ATen/ATen.h>

namespace moe {
// runMoe consumes float logits even when its activation template is half or
// bfloat16. Return an owning Tensor so the storage survives the launch.
inline at::Tensor router_logits_fp32(const at::Tensor& logits) {
    return logits.to(at::kFloat);
}
}  // namespace moe
