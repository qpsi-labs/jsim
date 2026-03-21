import unittest

import numpy as np

from fhop_rl_env import OSRJammer, PatternBank


class TestOSRJammer(unittest.TestCase):
    def test_known_jammer_has_high_max_overlap(self) -> None:
        nfft = 64
        n_data = 48
        n_patterns = 16
        pb = PatternBank(nfft, n_data, n_patterns)

        rng = np.random.RandomState(0)
        jammer = OSRJammer(
            pool=pb.pool,
            known_templates=pb.patterns,
            partial_frac=0.25,
            hop_every_frames=5,
            mode="known",
            known_overlap_frac=0.6,
            known_prob=0.5,
            rng=rng,
        )
        self.assertTrue(jammer.true_is_known)

        ov = jammer.overlap_vector_with_templates()
        # With partial_frac=0.25 and the default template sizes, the maximum
        # possible overlap_fraction_with(template) is about jam_size/n_data.
        # For nfft=64: pool_len=62 -> jam_size=16; n_data=48 -> 16/48=0.333...
        self.assertGreaterEqual(float(np.max(ov)), 0.30)

    def test_unknown_jammer_has_lower_max_overlap(self) -> None:
        nfft = 64
        n_data = 48
        n_patterns = 16
        pb = PatternBank(nfft, n_data, n_patterns)

        rng = np.random.RandomState(1)
        jammer = OSRJammer(
            pool=pb.pool,
            known_templates=pb.patterns,
            partial_frac=0.25,
            hop_every_frames=5,
            mode="unknown",
            known_overlap_frac=0.6,
            known_prob=0.5,
            rng=rng,
        )
        self.assertFalse(jammer.true_is_known)

        ov = jammer.overlap_vector_with_templates()
        # For random subsets, max overlap is usually much lower than the known target.
        self.assertLessEqual(float(np.max(ov)), 0.45)


if __name__ == "__main__":
    unittest.main()

