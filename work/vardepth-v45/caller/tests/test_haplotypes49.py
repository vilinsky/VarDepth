"""Exercise independent fragment likelihoods, multiallelic gains and partial-read guards."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'postlib'))
from haplotypes49 import Edit, Observation, choose, deduplicate, render


def observations(alleles, direction='full'):
    return [Observation(s, direction, n + 1, bool(n % 2)) for n, s in enumerate(alleles)]


class HaplotypeTests(unittest.TestCase):
    def test_joint_length_genotype_recovers_two_distinct_alternates(self):
        a, b, reference = 'CCATATATAA', 'CCATATATATAA', 'CCATAA'
        current = {tuple(sorted((a, reference)))}
        options = {tuple(sorted((a, b))), (a, a), (b, b)}
        reads = observations([a, b] * 8)
        result = choose(current, options, reads, False, 12, 3, 8)
        self.assertEqual(result[1], tuple(sorted((a, b))))
        self.assertEqual(result[2:], ([8, 8], 16))

    def test_dosage_correction_respects_spanning_depth(self):
        reference, alt = 'ACCCCT', 'ACCCT'
        current = {tuple(sorted((alt, reference)))}
        reads = observations([alt] * 8)
        self.assertEqual(choose(current, {(alt, alt)}, reads, True, 14, 3, 7)[1], (alt, alt))
        self.assertIsNone(choose(current, {(alt, alt)}, observations([alt] * 25, 'left'),
                                 True, 14, 3, 7))

    def test_stutter_and_duplicate_conflicts_do_not_support_new_allele(self):
        a, b = 'TCACACAGG', 'TCACAGG'
        reads = observations([a] * 22 + [b] * 2)
        self.assertIsNone(choose({(a, a)}, {tuple(sorted((a, b)))}, reads, True, 10, 3))
        self.assertIsNone(deduplicate(reads[-1:] + reads[:1]))

    def test_nearby_snp_is_rendered_with_indel_on_same_copy(self):
        r = 'ACAGGCC'
        self.assertEqual(render(10, r, [Edit(10, 'AC', 'A'), Edit(15, 'C', 'T')]), 'AAGGTC')
        self.assertIsNone(render(10, r, [Edit(10, 'ACAGG', 'A'), Edit(13, 'G', 'A')]))


if __name__ == '__main__':
    unittest.main()
