# TensorRT-LLM MoE as a PyTorch extension

This repository preserves an experimental integration of NVIDIA's TensorRT-LLM mixture-of-experts kernels. It exposes a fused expert layer to PyTorch and checks its output against a reference built from PyTorch operations. The integration is frozen at this repository. For current development, see [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) and [SGLang's MoE implementations](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe).

## Follow one routed token

1. Start at the [PyTorch test](tests/tensorrt_llm_moe_test.py). Its reference selects the top-k experts, computes both expert projections with an activation between them, and combines the weighted outputs.
2. Follow `trt_llm_fused_moe` through the [PyTorch binding](moe/moe.cpp) into the [routing kernels](cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.cu) and the [expert GEMM launchers](cpp/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers).
3. Compare the fused result to the reference with `torch.testing.assert_close`. The test includes 32 experts, top-2 and top-4 routing, and separate tolerances for FP32, FP16 and BF16.

## Work through one token on a CPU

Start with `x = [2, -1]` and gate logits `log([6, 3, 1])`. Softmax gives probabilities `[0.6, 0.3, 0.1]`. Top-2 routing keeps experts 0 and 1. The selected probabilities sum to 0.9, so the [reference](tests/tensorrt_llm_moe_test.py) renormalizes them to 2/3 and 1/3 before combining expert outputs.

Take the first projection and activation as identity. Give the three experts second projections of I, 4I and 99I.

| Expert | Output if evaluated | Weight after top-2 |
| ---: | --- | ---: |
| 0 | [2, −1] | 2/3 |
| 1 | [8, −4] | 1/3 |
| 2 | [198, −99] | 0 |

The weighted result is `[4, -2]`. Without renormalization it would be `[3.6, -1.8]`. The deliberately large third expert makes accidental inclusion easy to spot.

Run the [CPU test](tests/test_routing_cpu.py) from the repository root in an environment with PyTorch and `parameterized` installed.

```sh
python tests/test_routing_cpu.py -v
```

A second test evaluates all four experts using two tensor contractions with SiLU between them. It sorts logits, applies softmax only to selected logits and compares against the row-by-row implementation for k=1, 2 and 4. The gate inputs cover FP32, FP16 and BF16. The CPU projections use FP32. The fixture avoids ties so it makes no assumption about tie ordering.

These tests exercise reference arithmetic only. They do not import the extension, check the packed CUDA weights or demonstrate fused performance.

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

The output side needs the same care. Inside [runMoe](cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.cu), `token_topk_final_scales_void` becomes a `float*` before selecting experts. For 257 rows and top-4 routing, the 1,028 scales need 4,112 bytes even for FP16 activations. An activation-typed allocation would reserve only 2,056 bytes. The CPU test checks the scale buffer separately from the input conversion.

### Verify fused routing on a GPU

[The fused check](tests/check_fused_router.py) uses a 32-expert layer with hidden width 256 and intermediate width 512. It evaluates every expert in FP32, sorts the gate logits and normalizes the selected scores as a separate reference. In the fused call the expert weights are transposed into the expected storage layout. Integer logits rotate the winning expert with each row and avoid ambiguous ties. Every case checks shape, dtype, unchanged gate inputs, per-element tolerances and a relative L2 bound.

To build in place, initialize the pinned submodule as above. When only the public TensorRT headers are installed, point `TENSORRT_INCLUDE_DIR` to the directory containing `NvInferRuntime.h`. This extension uses the TensorRT data type declarations. It does not build the TensorRT plugins. Without that variable, the original system library link is retained.

On one B200 the [compatibility build](tests/validation/b200/README.md) passed the 48 existing configurations and 12 additional checks against the independent FP32 calculation. Compute Sanitizer reported zero errors on the 12 extra cases. This used the existing SM80 kernels via PTX. The logs include the warning about the lack of a dedicated SM100 tactic.
