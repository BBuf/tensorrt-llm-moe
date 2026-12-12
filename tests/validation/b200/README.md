# Fused MoE routing check on one NVIDIA B200

This run loaded the built `tensorrt_llm_moe` CUDA extension. The layer used 32 experts, top-2 or top-4 routing, renormalized weights and SiLU. The same binary ran both versions of the existing test and the independent calculation.

| Check | Workload | Result |
| --- | --- | --- |
| [Original test](legacy.log) at [2cbf511](https://github.com/BBuf/tensorrt-llm-moe/blob/2cbf511/tests/tensorrt_llm_moe_test.py) | 2, 16, 512, 2,048 rows × 1,024 or 2,048 hidden × two k values × three dtypes, intermediate 4,096 | 48/48 passed |
| [Current test](reference.log) at [3e4d877](https://github.com/BBuf/tensorrt-llm-moe/blob/3e4d877/tests/tensorrt_llm_moe_test.py) | Same matrix, updated row-by-row reference | 48/48 passed |
| [Independent FP32 reference](fused.log) | 3 or 257 rows × two k values × three dtypes, hidden 256, intermediate 512 | 12/12 passed |
| [Compute Sanitizer memcheck](memcheck.log) | All 12 independent cases, PyTorch CUDA caching allocator disabled | 0 errors |

The two historical test logs each show three unittest methods. Each method loops over 16 shapes. They compare the same configurations, so the second run does not add 48 distinct shapes. The [independent test](../../check_fused_router.py) uses the same inputs for both k values. The numerical records from its plain and memcheck runs were byte-identical. Each JSON line in the log contains the device or a single result. The intervening warnings come from the C++ binding.

| Input dtype | Largest absolute error | Largest relative L2 error |
| --- | ---: | ---: |
| FP32 | 4.7684e-7 | 5.6636e-7 |
| FP16 | 4.8864e-4 | 3.6785e-4 |
| BF16 | 4.2215e-3 | 2.9948e-3 |

## Reproduce the compatibility build

The test used the `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` image, Python 3.11.13, PyTorch 2.8.0+cu128, driver 580.173.02, NVCC 12.8.93, GCC 11.4.0 and Compute Sanitizer 2025.1.0.0. The build used [CUTLASS 19b4c5e](https://github.com/NVIDIA/cutlass/tree/19b4c5e065e7e5bbc8082dfc7dbd792bdac850fc) and the public headers from [TensorRT 10.0.1](https://github.com/NVIDIA/TensorRT/tree/d2f4ef789a9a6ffdf37b55c3f81b486225f6b380/include). Set `TENSORRT_INCLUDE_DIR` to the absolute path to those headers. In a fresh checkout run the following from the repository root.

```sh
git submodule update --init 3rdparty/cutlass
python -m pip install parameterized==0.9.0 ninja
export TENSORRT_INCLUDE_DIR=/path/to/TensorRT/include
export TORCH_CUDA_ARCH_LIST='8.0+PTX'
MAX_JOBS=3 NVCC_THREADS=2 python setup.py build_ext --inplace
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
python tests/tensorrt_llm_moe_test.py -v
python -u tests/check_fused_router.py
PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck \
  --target-processes application-only --error-exitcode 77 \
  python -u tests/check_fused_router.py
```

To replay the original reference, use a checkout that also has the old commit and run `git show 2cbf511:tests/tensorrt_llm_moe_test.py | python - -v` with the same `PYTHONPATH`.

The [binding](../../../moe/moe.cpp) emits `WARNING: Could not find config for sm version 100` and falls back to the first available tactic. The [heuristic](../../../cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp) offers Hopper tactics only on SM90. The [runner](../../../cpp/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_template.h) permits an Ampere implementation on newer devices. Both `cuobjdump -lelf` and `cuobjdump -lptx` listed only SM80 targets in this build. These results cover the PTX compatibility path. They do not verify native Blackwell performance, Hopper TMA kernels or other model configurations.
