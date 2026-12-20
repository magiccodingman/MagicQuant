import unittest

from trace_interior_predictions import trace


class InteriorTraceTests(unittest.TestCase):
    def test_anchors_windows_and_signed_near_misses(self):
        common = {"PredictedKld": .06, "FinalPredictedKld": .061, "map_id": 4}
        rows = [dict(common, PredictionRank=rank, IsProtectedAnchor=protected, PredictedSizeBytes=size)
                for rank, protected, size in ((1, True, 50), (2, False, 50), (3, False, 80))]
        policy = ((0, .11), (100, .01), [(0, 75)])
        normal = trace(rows, *policy, 0, .02, .05)
        near = trace(rows, *policy, -.002, .02, .05)
        self.assertEqual([r["decision"] for r in normal], [
            "protected anchor", "below required improvement over predicted line", "outside covered windows"])
        self.assertEqual(near[1]["decision"], "eligible for prioritization")
        self.assertLess(near[1]["gain"], 0)


if __name__ == "__main__":
    unittest.main()
