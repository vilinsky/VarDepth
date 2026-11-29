import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pysam

from test_filter_projection import FILTER, make_fixture, make_header
from apply44 import invariant
from apply46r import parent_filter, run, swaps, write_calls


class RecallRerankingTest(unittest.TestCase):
    def test_limits_per_bin_and_stable_ties(self):
        indices = np.arange(1000, 1200)
        accepted = np.arange(200) < 100
        scores = np.where(accepted, 0.2, 0.8)
        result = swaps(scores, accepted, indices, (50, 100))
        self.assertEqual(result[50], {1000, 1100})
        self.assertEqual(result[100], {1000, 1001, 1100, 1101})
        self.assertEqual(swaps(scores[:190], accepted[:190], indices[:190], (50,))[50], set())
        self.assertEqual(swaps(np.ones(200), accepted, indices, (500,))[500], set())

    def test_two_way_swap_changes_only_filter_and_maintains_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, changed = root/'parent.vcf', root/'changed.vcf.gz'
            header = make_header()
            header.info.add('V44OF', 1, 'String', 'Original filter')
            header.filters.add('V44LowConfidence', None, None, 'Below threshold')
            with pysam.VariantFile(parent, 'w', header=header) as writer:
                for i, status in enumerate(('PASS', 'V44LowConfidence', 'PASS')):
                    rec = writer.new_record(contig='chr1', start=10+i, alleles=('AC', 'A'))
                    rec.filter.add(status)
                    rec.info['V44OF'] = 'PASS' if i == 0 else 'LowQual'
                    rec.samples[0]['GT'] = (0, 1)
                    rec.samples[0].phased = True
                    writer.write(rec)
            delta = Counter()
            write_calls(parent, changed, {0, 1}, 'wes', 50, 'unit-test', delta)
            self.assertEqual(delta, {'promoted': 1, 'demoted': 1})
            with pysam.VariantFile(parent) as old, pysam.VariantFile(changed) as new:
                rows = list(new)
                self.assertEqual([list(r.filter) for r in rows], [['V44LowConfidence'], ['PASS'], ['PASS']])
                self.assertEqual([invariant(r) for r in old], [invariant(r) for r in rows])
            with self.assertRaisesRegex(ValueError, 'invariant failed'):
                write_calls(parent, root/'unbalanced.vcf.gz', {1}, 'wes', 50, 'unit-test')

    def test_public_entry_points_bed_eligibility_and_fallback_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'raw.vcf'
            make_fixture(source)
            capture = root/'capture.bed'
            capture.write_text('chr1\t0\t100000\n')
            for assay in ('lowpass', 'wes', 'hybrid', 'wgs'):
                bed = capture if assay in ('wes', 'hybrid') else None
                parent, current = root/(assay+'.parent.vcf.gz'), root/(assay+'.v46r.vcf.gz')
                base = parent_filter(source, parent, assay, bed)
                report = run(source, current, assay, bed)
                self.assertEqual(base['invariant_sha256'], report['invariant_sha256'])
                if bed is None:
                    self.assertEqual(parent.read_bytes(), current.read_bytes())
                    self.assertEqual(Path(str(parent)+'.tbi').read_bytes(), Path(str(current)+'.tbi').read_bytes())
                else:
                    self.assertEqual(report['reranking']['pairs'], 0)
                    with pysam.VariantFile(parent) as old, pysam.VariantFile(current) as new:
                        self.assertEqual([str(r) for r in old], [str(r) for r in new])
                self.assertEqual(json.loads(Path(str(current)+'.filter.json').read_bytes()), report)
            policy = json.loads((FILTER/'model46r.json').read_bytes())
            self.assertEqual(policy['budget_basis_points'], {'lowpass': 0, 'wes': 50, 'hybrid': 50})


if __name__ == '__main__':
    unittest.main()
