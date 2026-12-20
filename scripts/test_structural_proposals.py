import unittest

from structural_proposals import propose


class StructuralProposalTests(unittest.TestCase):
    def test_bands_preserve_protected_tensors_and_deduplicate(self):
        early = "blk.0.shortconv.in_proj.weight"
        late = "blk.6.shortconv.in_proj.weight"
        norm = "blk.0.attn_norm.weight"
        incumbent = {early: "IQ3", late: "IQ3", norm: "F32"}
        donor = {early: "IQ4", late: "IQ4", norm: "IQ4"}
        sizes = {(name, mode): width for name in (early, late) for mode, width in (("IQ3", 5), ("IQ4", 9))}
        seen = set()
        kwargs = dict(block_count=7, target_delta=4, min_delta=1, max_delta=8, limit=1, seen=seen)
        first = propose(incumbent, donor, sizes, **kwargs)
        second = propose(incumbent, donor, sizes, **kwargs)
        self.assertEqual(first[0].group, "shortconv.in_proj.weight@early")
        self.assertEqual(second[0].group, "shortconv.in_proj.weight@late")
        self.assertEqual(first[0].assignments[norm], "F32")
        self.assertEqual(propose(incumbent, donor, sizes, **{**kwargs, "limit": 0}), [])

    def test_mismatched_tensor_universe_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "universes"):
            propose({"a": "IQ3"}, {}, {}, block_count=1, target_delta=1,
                    min_delta=1, max_delta=2, limit=1, seen=set())
