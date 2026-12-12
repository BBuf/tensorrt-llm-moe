# TensorRT-LLM MoE as a PyTorch extension

This repository preserves an experimental integration of NVIDIA's TensorRT-LLM mixture-of-experts kernels. It exposes a fused expert layer to PyTorch and checks its output against a reference built from PyTorch operations. The integration is frozen at this repository. For current development, see [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) and [SGLang's MoE implementations](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe).

## Follow one routed token

1. Start at the [PyTorch test](tests/tensorrt_llm_moe_test.py). Its reference selects the top-k experts, computes both expert projections with an activation between them, and combines the weighted outputs.
2. Follow `trt_llm_fused_moe` through the [PyTorch binding](moe/moe.cpp) into the [routing kernels](cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.cu) and the [expert GEMM launchers](cpp/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers).
3. Compare the fused result to the reference with `torch.testing.assert_close`. The test includes 32 experts, top-2 and top-4 routing, and separate tolerances for FP32, FP16 and BF16.

## Historical build and test

Use a Linux environment with CUDA-enabled PyTorch, the NVIDIA CUDA toolkit and TensorRT development headers. The build script lists SM80 and SM90 and checks the toolkit version. The CUTLASS submodule must be present. [Build configuration](setup.py) · [CUTLASS submodule settings](.gitmodules)

```sh
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -m pip install parameterized
python setup.py develop
python tests/tensorrt_llm_moe_test.py
```

### Check the router's FP32 buffer separately

The [entry point](moe/moe.cpp) accepts gate logits in the activation dtype. The [runner](cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.h) consumes `float const*`. Casting a pointer cannot convert FP16 or BF16 values into FP32. For example, a 2 × 3 half-precision gate matrix stores 12 bytes. Reading six floats requires 24 bytes. The [conversion](moe/router_logits.h) keeps an owning tensor alive through the call and reuses FP32 input storage when possible.

With PyTorch installed and a C++20 compiler on macOS or Linux, run `python tests/check_router_logits.py`. It builds a small CPU executable against the installed ATen libraries and checks every converted value, including a rounded fraction, input immutability and the FP32 no-copy case. It does not build the extension or exercise a CUDA kernel. The fused tests above still require a compatible GPU build.
