"""Guard the direct-read concordance and genotype dosage rules at high coverage."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from read_consensus48 import FREEBAYES, NAMES, PILEUP, PROFILES, Support, indel_vote, read_votes, snp_vote


class ReadConsensusTests(unittest.TestCase):
    def test_pileup_modes_only_count_once(self):
        features = np.full((2, len(NAMES)), np.nan)
        features[0, PILEUP] = 1
        features[1, FREEBAYES] = 1
        self.assertEqual(read_votes(features).tolist(), [1, 1])
        features[0, FREEBAYES] = 1
        self.assertEqual(read_votes(features).tolist(), [2, 1])

    def test_repeat_rescue_requires_explicit_opt_in_and_adequate_reads(self):
        support = Support(ref=8, alt=7, alt_starts=5, alt_orientations=2, shifts=6)
        self.assertEqual(indel_vote(0, support, [2, 0], PROFILES['indels']), 0)
        self.assertEqual(indel_vote(0, support, [1, 0], PROFILES['repeat-strong']), 0)
        self.assertEqual(indel_vote(0, support, [2, 0], PROFILES['repeat-strong']), 1)

    def test_repeat_filter_counts_length_contradictions(self):
        support = Support(ref=15, alt=1, other=2, alt_starts=1, shifts=6)
        self.assertEqual(indel_vote(1, support, [0, 0], PROFILES['filter']), 0)
        self.assertEqual(indel_vote(1, support, [1, 0], PROFILES['filter']), 1)
        self.assertEqual(indel_vote(1, Support(shifts=6), [0, 0], PROFILES['filter']), 1)

    def test_snp_proposals_respect_direct_genotype(self):
        self.assertEqual(snp_vote(0, 9, 5, [2, 0], PROFILES['both']), 1)
        self.assertEqual(snp_vote(1, 9, 5, [0, 2], PROFILES['both']), 1)
        self.assertEqual(snp_vote(0, 0, 13, [0, 2], PROFILES['both']), 2)


if __name__ == '__main__':
    unittest.main()
