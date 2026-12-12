"""Check the built extension on a single GPU against an independent FP32 oracle.

Run from the repository root with PYTHONPATH=. python tests/check_fused_router.py.
Each JSON line reports one completed case. A mismatch raises immediately.
"""
import json
import math

import torch
import torch.nn.functional as F


def make_case(rows, dtype, device):
    # Integer logits avoid rounded ties. Across 257 rows every expert wins and
    # the FP32 routing weights exceed the size of a 16-bit allocation by >1 KiB.
    experts, hidden, intermediate = 32, 256, 512
    generator = torch.Generator().manual_seed(73 + rows)

    def random(shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to(device=device, dtype=dtype)

    x = random((rows, hidden), 0.5)
    logits = torch.arange(experts)[None, :] - 7 * torch.arange(rows)[:, None]
    logits = (logits.remainder(experts) - experts // 2).to(device=device, dtype=dtype)
    w1 = random((experts, hidden, intermediate), 1 / math.sqrt(hidden))
    w2 = random((experts, intermediate, hidden), 1 / math.sqrt(intermediate))
    return x, logits, w1, w2


def reference(x, logits, w1, w2, k):
    # Evaluate every expert before routing. Sort logits, then normalize only
    # the selected scores, independently of the fused top-k softmax implementation.
    hidden = torch.einsum("rh,ehi->rei", x.float(), w1.float())
    outputs = torch.einsum("rei,eih->reh", F.silu(hidden), w2.float())
    scores, indices = logits.float().sort(dim=1, descending=True)
    scales = scores[:, :k].softmax(dim=1)
    rows = torch.arange(x.shape[0], device=x.device)[:, None]
    return (outputs[rows, indices[:, :k]] * scales[..., None]).sum(dim=1)


def packed(weights):
    # The binding retains the original sizes but reads each expert transposed.
    return weights.transpose(1, 2).contiguous().view_as(weights)


@torch.no_grad()
def main():
    import tensorrt_llm_moe

    torch.set_float32_matmul_precision("highest")
    print(json.dumps(dict(
        device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
    )), flush=True)
    for dtype, atol, rtol, l2_limit in [
        (torch.float32, 1e-5, 1e-3, 1e-4),
        (torch.float16, 1e-2, 1e-1, 5e-3),
        (torch.bfloat16, 1e-2, 1e-1, 3e-2),
    ]:
        for rows in (3, 257):
            x, logits, w1, w2 = make_case(rows, dtype, "cuda")
            before = logits.clone()
            for k in (2, 4):
                expected = reference(x, logits, w1, w2, k)
                result = tensorrt_llm_moe.trt_llm_fused_moe(
                    x, logits, packed(w1), "silu", packed(w2), rows, k
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(logits, before, atol=0, rtol=0)
                if result.dtype != dtype or result.shape != expected.shape:
                    raise AssertionError("unexpected result dtype or shape")
                error = result.float() - expected
                relative_l2 = (error.norm() / expected.norm()).item()
                print(json.dumps(dict(
                    dtype=str(dtype), rows=rows, k=k, max_abs=error.abs().max().item(),
                    relative_l2=relative_l2, atol=atol, rtol=rtol, l2_limit=l2_limit,
                ), allow_nan=False), flush=True)
                torch.testing.assert_close(result.float(), expected, atol=atol, rtol=rtol)
                if relative_l2 > l2_limit:
                    raise AssertionError(f"relative L2 error {relative_l2} exceeds {l2_limit}")


if __name__ == "__main__":
    main()
