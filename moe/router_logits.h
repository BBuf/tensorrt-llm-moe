#pragma once

#include <ATen/ATen.h>

namespace moe {
// runMoe consumes float logits even when its activation template is half or
// bfloat16. Return an owning Tensor so the storage survives the launch.
inline at::Tensor router_logits_fp32(const at::Tensor& logits) {
    return logits.to(at::kFloat);
}

// selectExpertsForTokens writes one float per selected expert. The runMoe
// interface takes void*, so an activation-typed buffer would silently underallocate.
inline at::Tensor router_scales_fp32(const at::Tensor& logits, int64_t k) {
    return at::empty({logits.size(0), k}, logits.options().dtype(at::kFloat));
}
}  // namespace moe
