"""Exercise the historical MoE reference without loading the CUDA extension."""
import unittest

import torch
import torch.nn.functional as F

import tensorrt_llm_moe_test as moe


class RoutingTest(unittest.TestCase):
    def test_hand_computed_top_two(self):
        logits = torch.tensor([[6., 3., 1.]]).log()
        scales, experts = moe.select_experts(logits, 2)
        self.assertEqual(experts.tolist(), [[0, 1]])
        torch.testing.assert_close(scales, torch.tensor([[2 / 3, 1 / 3]]))
        identity = torch.eye(2)
        data = {
            "input_activations": torch.tensor([[2., -1.]]),
            "gating_output": logits,
            "fc1_expert_weights_for_ref": identity.repeat(3, 1, 1),
            "fc2_expert_weights_for_ref": torch.stack((identity, 4 * identity, 99 * identity)),
        }
        result = moe.TestMoe().run_ref_moe(data, k=2, activation_str="identity")
        torch.testing.assert_close(result, torch.tensor([[4., -2.]]))

    def test_dense_oracle(self):
        # Evaluate *all* experts first, then gather by sorted logits. This avoids
        # sharing the reference's per-row matmul or its softmax->topk route.
        rng = torch.Generator().manual_seed(73)
        logits = torch.tensor([[3., 0., 1., 2.], [-3., -1., 0., 2.], [0., 2., -2., 1.]])
        x = torch.randn(3, 2, generator=rng)
        w1 = torch.randn(4, 2, 5, generator=rng)
        w2 = torch.randn(4, 5, 2, generator=rng)
        all_outputs = torch.einsum("tei,eih->teh", F.silu(torch.einsum("th,ehi->tei", x, w1)), w2)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for k in (1, 2, 4):
                with self.subTest(dtype=dtype, k=k):
                    scores = logits.to(dtype)
                    before = scores.clone()
                    data = {
                        "input_activations": x, "gating_output": scores,
                        "fc1_expert_weights_for_ref": w1, "fc2_expert_weights_for_ref": w2,
                    }
                    actual = moe.TestMoe().run_ref_moe(data, k, "silu")
                    selected, indices = scores.float().sort(dim=1, descending=True)
                    weights = selected[:, :k].softmax(dim=1)
                    selected_outputs = all_outputs[torch.arange(3)[:, None], indices[:, :k]]
                    expected = (weights[..., None] * selected_outputs).sum(dim=1)
                    torch.testing.assert_close(actual, expected)
                    self.assertIs(data["gating_output"], scores)
                    torch.testing.assert_close(scores, before, atol=0, rtol=0)

    def test_invalid_shapes(self):
        for logits, k in ((torch.zeros(1, 3), 0), (torch.zeros(1, 3), 4), (torch.zeros(3), 1)):
            with self.assertRaises(ValueError):
                moe.select_experts(logits, k)


if __name__ == "__main__":
    unittest.main()
