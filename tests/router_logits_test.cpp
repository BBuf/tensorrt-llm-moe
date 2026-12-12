// Standalone CPU test of the same ATen conversion used by the CUDA binding.
#include "../moe/router_logits.h"
#include <iostream>

int main() {
    const auto scores = at::tensor({-4.5f, 0.1f, 6.25f, 0.0f, 0.125f, 9.0f}).view({2, 3});
    for (const auto dtype : {at::kFloat, at::kHalf, at::kBFloat16}) {
        const auto input = scores.to(dtype);
        const auto saved = input.clone();
        const auto converted = moe::router_logits_fp32(input);
        TORCH_CHECK(converted.scalar_type() == at::kFloat);
        TORCH_CHECK(converted.sizes() == input.sizes());
        TORCH_CHECK(converted.is_contiguous());
        TORCH_CHECK(converted.device() == input.device());
        TORCH_CHECK(input.equal(saved));
        // Compare to the quantized input, not to the original unrounded literal.
        const auto* data = converted.data_ptr<float>();
        for (int64_t i = 0; i < input.numel(); ++i) {
            TORCH_CHECK(data[i] == input.flatten()[i].item<float>());
        }
        TORCH_CHECK((input.data_ptr() == converted.data_ptr()) == (dtype == at::kFloat));
        const auto scales = moe::router_scales_fp32(input, 2);
        TORCH_CHECK(scales.scalar_type() == at::kFloat);
        TORCH_CHECK(scales.sizes() == at::IntArrayRef({2, 2}));
        TORCH_CHECK(scales.device() == input.device());
        TORCH_CHECK(scales.is_contiguous());
        TORCH_CHECK(scales.numel() * scales.element_size() == 16);
        std::cout << dtype << ": " << input.numel() * input.element_size() << " -> "
                  << converted.numel() * converted.element_size() << " bytes, values OK\n";
    }
}
