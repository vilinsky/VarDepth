"""Check repeat-equivalent placements, independent fragments and guarded genotype changes."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchored_reconcile48 import GP_COLUMNS, NAMES, indel_genotype, snp_genotype
from anchored48 import ALT, OTHER, Support, anchored_allele, collect, match_runs, window

PREFIX = 'ATTCGATCAGCC'
SUFFIX = 'GCTATGCCTTGGGAGGCTCCCA'
REFERENCE = PREFIX + 'AAAAAA' + SUFFIX
START = len(PREFIX)
KEY = (START - 1, 'C', 'CA')


def fragment(name, start, cigar, sequence, group='w', flag=0, quality=35):
    read = pysam.AlignedSegment()
    read.query_name = name
    read.reference_id = 0
    read.reference_start = start
    read.cigarstring = cigar
    read.query_sequence = sequence
    read.query_qualities = pysam.qualitystring_to_array(chr(33 + quality) * len(sequence))
    read.mapping_quality = 55
    read.flag = flag
    read.set_tag('RG', group)
    return read


class AnchoredTests(unittest.TestCase):
    def setUp(self):
        self.model = window(KEY, REFERENCE)
        self.alternate = PREFIX + 'AAAAAAA' + SUFFIX

    def classify(self, read):
        blocks, skips = match_runs(read)
        return anchored_allele(self.model, blocks, skips, read.query_sequence, read.query_qualities)

    def test_read_with_equivalent_gap_placement(self):
        self.assertEqual(self.model.shifts, 6)
        for left in (12, 14, 18):
            read = fragment('a', 0, f'{left}M1I{len(REFERENCE)-left}M', self.alternate)
            self.assertEqual(self.classify(read), ALT)

    def test_reclassified_stutter_and_missing_flanks(self):
        read = fragment('other', 0, f'18M2I{len(SUFFIX)}M', PREFIX + 'AAAAAAAA' + SUFFIX)
        self.assertEqual(self.classify(read), OTHER)
        linked = fragment('linked', 0, f'18M1I{len(SUFFIX)}M', PREFIX + 'AAATAAA' + SUFFIX)
        self.assertIsNone(self.classify(linked))
        short = fragment('unanchored', 0, '12M1I6M', self.alternate[:19])
        self.assertIsNone(self.classify(short))
        low = fragment('low', 0, f'18M1I{len(SUFFIX)}M', self.alternate, quality=12)
        self.assertIsNone(self.classify(low))
        skip = fragment('N', 0, f'12M6N{len(SUFFIX)}M', PREFIX + SUFFIX)
        self.assertIsNone(self.classify(skip))

    def test_different_libraries_and_terminal_conflict(self):
        header = {'HD': {'SO': 'coordinate'}, 'SQ': [{'SN': 'chr22', 'LN': len(REFERENCE)}],
                  'RG': [{'ID': 'w', 'LB': 'wgs'}, {'ID': 'w2', 'LB': 'wgs'}, {'ID': 'e', 'LB': 'wes'}]}
        full = f'{len(REFERENCE)}M'
        variant = f'18M1I{len(SUFFIX)}M'
        with tempfile.TemporaryDirectory() as tmp:
            bam = Path(tmp) / 'test.bam'
            with pysam.AlignmentFile(bam, 'wb', header=header) as writer:
                writer.write(fragment('repeated', 0, variant, self.alternate))
                writer.write(fragment('repeated', 0, variant, self.alternate, 'w2', 16))
                writer.write(fragment('repeated', 0, full, REFERENCE, 'e'))
                writer.write(fragment('conflict', 0, full, REFERENCE))
                writer.write(fragment('conflict', 0, variant, self.alternate))
                writer.write(fragment('conflict', 0, full, REFERENCE))
                writer.write(fragment('duplicate', 0, variant, self.alternate, flag=1024))
            pysam.index(str(bam))
            with pysam.AlignmentFile(bam) as reads:
                support = collect(reads, 'chr22', REFERENCE, [KEY])[KEY]
        self.assertEqual(support, Support(1, 1, 0, 1, 1, 2, 6))

    def test_drop_repeat_stutter_and_never_treat_missing_flanks_as_ref(self):
        x = np.full((2, len(NAMES)), np.nan)
        self.assertEqual(indel_genotype(1, Support(ref=14, alt=1, shifts=6), x, 'repeat')[0], 0)
        self.assertEqual(indel_genotype(1, Support(shifts=6), x, 'repeat')[0], 1)
        self.assertEqual(indel_genotype(1, Support(ref=14, alt=1, shifts=0), x, 'repeat')[0], 1)

    def test_snp_posteriors_require_consensus_and_respect_reads(self):
        x = np.full((2, len(NAMES)), np.nan)
        x[0, GP_COLUMNS] = [.995, .99]
        x[1, GP_COLUMNS] = [.001, .001]
        self.assertEqual(snp_genotype(0, 0, 0, x, 'strict')[0], 1)
        self.assertEqual(snp_genotype(0, 4, 0, x, 'strict')[0], 0)
        x[0, GP_COLUMNS[1]] = .01
        self.assertEqual(snp_genotype(0, 0, 0, x, 'strict')[0], 0)
        x[0, GP_COLUMNS] = .001
        self.assertEqual(snp_genotype(1, 2, 0, x, 'strict')[0], 0)
        self.assertEqual(snp_genotype(1, 2, 1, x, 'strict')[0], 1)


if __name__ == '__main__':
    unittest.main()
