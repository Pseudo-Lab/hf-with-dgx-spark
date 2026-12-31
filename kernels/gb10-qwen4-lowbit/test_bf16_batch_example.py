import unittest

import bf16_batch_example as app


def example(j):
    full = j < 256
    inp = {"text": "62", "ids": [21, 17, 248046], "proof": {"eos": True}}
    data = {
        "request_index": j,
        "batch_index": j // 128,
        "slot": j % 128,
        "batch_size": 128 if full else 5,
        "bf16_batch128": full,
        "rust_vocab32": full,
        "batch_state": "p8w16" if full else "triton",
        "prefill_group": 8,
        "expert_tile": 32 if full else 8,
        "attn_tile": 32 if full else 16,
        "rust_mixer": full,
        "engine": "stream",
        "profile": "lossless-plus",
        "thinking": False,
        "screen_head": False,
        "draft": None,
        "skip_idle_experts": False,
        "rust_gate_kv": True,
        "rust_attn_proj": True,
        "rust_experts": True,
        "rust_delta": True,
        "rust_qkv": True,
        "prompt_tokens": 42,
        "generated_ids": list(inp["ids"]),
        "text": "62",
        "eos": True,
    }
    return data, inp


class CLI(unittest.TestCase):
    def test_controls(self):
        x = app.inputs()
        self.assertEqual((len(x), len(set(x))), (261, 256))
        self.assertEqual(x[-1], x[244])

    def test_tail(self):
        for j in (0, 127, 128, 255, 256, 260):
            d, ref = example(j)
            app.match(j, d, ref)
            with self.assertRaisesRegex(ValueError, "decoder"):
                app.match(j, d | {"bf16_batch128": not d["bf16_batch128"]}, ref)
            d["generated_ids"][1] += 1
            with self.assertRaisesRegex(ValueError, "mismatch"):
                app.match(j, d, ref)

    def test_budget(self):
        v = {
            "reserve_bytes": 20 << 30,
            "limit_bytes": 8,
            "peak_allocated_bytes": 4,
            "peak_reserved_bytes": 7,
        }
        self.assertEqual(app.limits({"cuda_budget": v}), v)
        with self.assertRaisesRegex(ValueError, "limit"):
            app.limits({"cuda_budget": v | {"peak_reserved_bytes": 9}})


if __name__ == "__main__":
    unittest.main()
