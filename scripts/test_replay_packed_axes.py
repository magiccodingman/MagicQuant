import unittest

from replay_packed_axes import propose, score


class PackedAxisReplayTests(unittest.TestCase):
    def setUp(self):
        self.seeds = [
            {"requested": ["BF16", "BF16"], "bytes": 1_100_000_000, "kld": [0.03]},
            {"requested": ["Q4_K", "BF16"], "bytes": 1_060_000_000, "kld": [0.02]},
            {"requested": ["BF16", "Q6_K"], "bytes": 1_030_000_000, "kld": [0.04]},
        ]

    def test_additive_prediction_retains_signed_changes_and_predicted_bytes(self):
        policy = propose(self.seeds)
        result = policy["choices"][0]["proposal"]
        self.assertEqual(result["pair"], ["Q4_K", "Q6_K"])
        self.assertEqual(result["bytes"], 990_000_000)
        self.assertAlmostEqual(result["kld"], 0.03)
        scored = score(policy, {("Q4_K", "Q6_K"): (990_000_128, 0.025)})
        self.assertEqual(scored["max_size_error_bytes"], 128)
        self.assertTrue(scored["caps"][0]["recovered"])

    def test_proposal_rejects_mixed_oracle_measurements(self):
        with self.assertRaisesRegex(ValueError, "only source and singleton"):
            propose(self.seeds + [{"requested": ["Q4_K", "Q6_K"], "bytes": 1, "kld": [0]}])

    def test_unmeasured_pair_is_unscored(self):
        scored = score(propose(self.seeds), {})
        self.assertEqual(scored["paired_predictions"], 0)
        self.assertIsNone(scored["kld_mae"])
        self.assertIsNone(scored["caps"][0]["recovered"])


if __name__ == "__main__":
    unittest.main()
