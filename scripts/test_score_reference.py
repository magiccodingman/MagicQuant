import unittest

from score_reference import compatibility


class ReferenceCompatibilityTests(unittest.TestCase):
    def test_token_order_and_special_token_identity_are_required(self):
        baseline = {
            "architecture": "gemma3", "vocabulary": 256, "context": 2048,
            "tokenizer": {"tokenizer.ggml.tokens": ("array", "order-a"),
                          "tokenizer.ggml.bos_token_id": ("int", "bos-a")},
        }
        self.assertEqual(compatibility(baseline, baseline, 512), [])
        different = dict(baseline, tokenizer={"tokenizer.ggml.tokens": ("array", "order-b")})
        self.assertEqual(compatibility(baseline, different, 4096),
                         ["context", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.tokens"])


if __name__ == "__main__":
    unittest.main()
