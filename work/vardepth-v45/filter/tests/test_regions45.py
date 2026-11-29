"""Indel BED gates the refinement only; full unscoped v44 context remains available."""
import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pysam
from test_filter_projection import FILTER, MODEL, make_header
from apply44 import apply, invariant
from regions45 import IndelRegions, RULE

REFINED = FILTER/'model45_indel.json'


class IndelRegionsTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_unsorted_merged_multicontig_and_invalid_input(self):
        p = self.root/'sample.bed.gz'
        p.write_bytes(gzip.compress(b'# header\n\nchr2\t1\t3\nchr1\t5\t8\nchr1\t2\t5\nchr1\t7\t10\n'))
        r = IndelRegions(p)
        self.assertEqual(r.sha256, hashlib.sha256(p.read_bytes()).hexdigest())
        r.validate(make_header())
        self.assertEqual([i for i in range(12) if r.contains('chr1', i)], list(range(2, 10)))
        self.assertTrue(r.contains('chr2', 1))
        self.assertFalse(r.contains('2', 1))
        for bed in ('# comment\n\n', 'chr1 3 3', 'chr1 -2 4', 'chr1 9 2', 'chr1 2', '. 1 2',
                    '1 1 2', 'chr1 1 100001'):
            with self.subTest(bed=bed), self.assertRaises(ValueError):
                p.write_text(bed)
                IndelRegions(p).validate(make_header())

    def test_only_anchored_indels_receive_the_refinement(self):
        src = self.root/'source.vcf'
        with pysam.VariantFile(src, 'w', header=make_header()) as out:
            for pos in range(8, 17):
                # Deletion at start 9 overlaps the BED [10,14) but its original anchor precedes it.
                alleles = ('AAA', 'A') if pos != 12 else ('A', 'C')
                v = out.new_record(contig='chr1', start=pos, alleles=alleles, id='row'+str(pos), qual=20)
                v.filter.add('LowQual')
                c = v.samples[0]
                c['GT'] = (0, 1)
                c.phased = True
                c['DP'] = 20
                c['AD'] = (10, 10)
                out.write(v)
        bed = self.root/'capture.bed'
        bed.write_text('chr1 10 14\n')
        paths = [self.root/(s+'.vcf.gz') for s in ('base', 'refined', 'scoped')]
        apply(src, paths[0], MODEL)
        def flip(m, a, x, keep, p, **kw):
            return ~keep
        with patch('indel45.decide', side_effect=flip):
            apply(src, paths[1], REFINED)
            receipt = apply(src, paths[2], REFINED, indel_regions=bed)
        self.assertEqual(receipt['indel_regions'], {'sha256': hashlib.sha256(bed.read_bytes()).hexdigest(), 'rule': RULE})
        self.assertEqual(receipt['counts']['indel_inside_regions'], 3)
        self.assertEqual(receipt['counts']['indel_outside_regions'], 5)
        with pysam.VariantFile(src) as original, pysam.VariantFile(paths[0]) as base, \
             pysam.VariantFile(paths[1]) as refined, pysam.VariantFile(paths[2]) as scoped:
            self.assertNotIn('VarDepth_indel_regions_sha256', str(base.header))
            self.assertIn(receipt['indel_regions']['sha256'], str(scoped.header))
            for o, b, f, r in zip(original, base, refined, scoped):
                expected = f if 10 <= r.start < 14 else b
                self.assertEqual(list(r.filter), list(expected.filter))
                self.assertEqual(r.samples[0].get('V44P'), b.samples[0].get('V44P'))
                self.assertEqual(invariant(o), invariant(r))
                if r.start == 12:
                    self.assertEqual(list(r.filter), list(b.filter))
                else:
                    self.assertNotEqual(list(b.filter), list(f.filter))
        with self.assertRaisesRegex(ValueError, 'requires a model'):
            apply(src, self.root/'bad.vcf.gz', MODEL, indel_regions=bed)


if __name__ == '__main__':
    unittest.main()
