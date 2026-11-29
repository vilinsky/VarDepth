"""Parity with the historical bcftools assessment view; exercise the public API."""
import math
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pysam
import pysam.bcftools

FILTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FILTER))
from apply44 import apply, invariant
from canonical44 import scoring_input
from features43 import features
from native44 import NativeScorer
from select_calls42 import transform

MODEL = FILTER / 'model44.json'


def make_header():
    h = pysam.VariantHeader()
    h.contigs.add('chr1', length=100000)
    h.add_sample('test')
    h.filters.add('LowQual', None, None, 'Low quality')
    h.filters.add('Hard', None, None, 'Hard filter')
    for name, count, kind in [
        ('GT', 1, 'String'), ('DP', 1, 'Integer'), ('AD', 'R', 'Integer'),
        ('AAD', 'R', 'Integer'), ('GQ', 1, 'Integer'), ('PS', 1, 'Integer'),
        ('PL', 'G', 'Integer'), ('GP', 'G', 'Float'), ('BGP', 'G', 'Float'),
        ('NGP', 'G', 'Float'),
    ]:
        h.formats.add(name, count, kind, name)
    for name, count, kind in [
        ('SOURCE', 1, 'String'), ('PANEL_AF', 'A', 'Float'), ('V36SRC', 1, 'String'),
    ]:
        h.info.add(name, count, kind, name)
    return h


def make_fixture(path):
    with pysam.VariantFile(path, 'w', header=make_header()) as out:
        rows = [(('A', 'G'), (0, 1), 1, 'LowQual')] * 20
        rows += [(('A', 'G'), (0, 1), 4, 'LowQual')]
        rows += [(('A', 'G'), (0, 0), 30, 'LowQual')] * 22
        rows += [(('A', 'G'), gt, 30, 'LowQual') for gt in [(None, None), (None, 1)]]
        rows += [(('A', 'G', 'TA', 'T'), gt, 11, 'LowQual')
                 for gt in [(2, 0), (1, 3), (3, 1), (2, 2)]]
        rows += [(('A', 'C', 'G'), (0, 2), 90, 'Hard'),
                 (('AC', 'GT'), (0, 1), 100, 'LowQual')]
        for pos, (alleles, gt, dp, status) in enumerate(rows, 1):
            r = out.new_record(contig='chr1', start=pos-1, alleles=alleles, id=f'r{pos}',
                               qual=-10 * math.log10(.2))
            r.filter.add(status)
            r.info['SOURCE'] = 'BOTH'
            r.info['V36SRC'] = 'native'
            r.info['PANEL_AF'] = tuple((i+1)/100 for i in range(len(alleles)-1))
            c = r.samples[0]
            c['GT'] = gt
            c.phased = all(a is not None for a in gt)
            c['PS'] = 1
            c['DP'] = dp
            c['GQ'] = 4
            if len(alleles) == 2:
                c['AD'] = (dp, 0)
                c['PL'] = (5, 0, 5)
                for tag in ('GP', 'BGP', 'NGP'):
                    c[tag] = (.2, .6, .2)
            else:
                n = len(alleles) * (len(alleles)+1) // 2
                c['PL'] = tuple(range(n))
                c['AD'] = tuple(range(len(alleles)))
                c['AAD'] = c['AD']
                for tag in ('GP', 'BGP', 'NGP'):
                    c[tag] = tuple((i+1)/(n*(n+1)/2) for i in range(n))
            out.write(r)


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / 'source.vcf'
        make_fixture(self.raw)
        # Independent implementation of the benchmark preparation, before bootstrap or truth.
        nonref = self.root / 'nonref.bcf'
        with pysam.VariantFile(self.raw) as reader:
            with pysam.VariantFile(nonref, 'wb', header=reader.header) as writer:
                for rec in reader:
                    gt = rec.samples[0]['GT']
                    if len(gt) == 2 and None not in gt and any(gt):
                        writer.write(rec)
        self.query = self.root / 'query.vcf.gz'
        pysam.bcftools.view('-a', '-Oz', '-o', str(self.query), str(nonref), catch_stdout=False)
        pysam.tabix_index(str(self.query), preset='vcf')
        self.sensitive = self.root / 'sensitive.vcf.gz'
        transform(self.raw, self.sensitive, 'sensitivity')

    def test_feature_vectors_and_remapped_genotypes(self):
        with scoring_input(self.sensitive, 50000, self.root) as (sample, _, medians, pairs):
            self.assertEqual(medians[('chr1', 0)], 1)
            with pysam.VariantFile(self.query) as official:
                for original, view in pairs:
                    if view is None:
                        continue
                    ref = next(official)
                    self.assertEqual(ref.id, original.id)
                    self.assertEqual(ref.alleles, view.alleles)
                    self.assertEqual(ref.samples[0]['GT'], view.samples[0]['GT'])
                    self.assertEqual(ref.samples[0].phased, view.samples[0].phased)
                    for tag in ('GP', 'BGP', 'NGP', 'AD', 'AAD', 'PL'):
                        np.testing.assert_equal(ref.samples[0].get(tag), view.samples[0].get(tag))
                    np.testing.assert_equal(ref.info['PANEL_AF'], view.info['PANEL_AF'])
                    np.testing.assert_equal(features(ref, sample, 1), features(view, sample, 1))
                self.assertIsNone(next(official, None))

    def test_final_decisions_and_original_records(self):
        out, control = self.root / 'out.vcf.gz', self.root / 'control.vcf.gz'
        receipt = apply(self.sensitive, out, MODEL)
        apply(self.query, control, MODEL)
        self.assertEqual(receipt['counts']['records'], 51)
        with pysam.VariantFile(control) as benchmark:
            expected = {r.id: (list(r.filter), r.samples[0].get('V44P')) for r in benchmark}
        with pysam.VariantFile(out) as checked, pysam.VariantFile(self.sensitive) as original:
            for record in checked:
                self.assertEqual(invariant(next(original)), invariant(record))
                if record.id in expected:
                    self.assertEqual((list(record.filter), record.samples[0].get('V44P')), expected[record.id])
                else:
                    self.assertEqual(list(record.filter), ['LowQual'])
            snv = next(checked.fetch('chr1', 20, 21))
            self.assertEqual(list(snv.filter), ['PASS'])
            self.assertAlmostEqual(snv.samples[0]['V44P'], .434232, places=6)
            self.assertEqual(list(next(checked.fetch('chr1', 49, 50)).filter), ['Hard'])
            self.assertEqual(list(next(checked.fetch('chr1', 50, 51)).filter), ['PASS'])

    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler unavailable')
    def test_native_and_numpy_backends(self):
        lib = self.root / 'libnative44.so'
        subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC',
                        str(FILTER / 'native44.cpp'), '-o', str(lib)], check=True)
        numpy_out, native_out = self.root / 'numpy.vcf.gz', self.root / 'native.vcf.gz'
        apply(self.raw, numpy_out, MODEL)
        with patch('policy44.infer', NativeScorer(lib)):
            apply(self.raw, native_out, MODEL)
        self.assertEqual(native_out.read_bytes(), numpy_out.read_bytes())

    def test_refinement_evidence_schema(self):
        from indel45 import extract
        for version, expected_total in [(1, 2), (2, 6)]:
            model = json.loads(MODEL.read_text())
            model['indel_refinement'] = {'name': 'integration fixture', 'version': version}
            path = self.root / f'model{version}.json'
            path.write_text(json.dumps(model))
            observations = {}

            def capture(record, sample):
                x = extract(record, sample)
                observations[record.id] = x
                return x

            with patch('indel45.extract', capture), patch('indel45.decide', side_effect=lambda m, a, x, keep, p, **kw: keep):
                result = apply(self.sensitive, self.root / f'v{version}.vcf.gz', path)
            self.assertEqual(observations['r46'][0], expected_total)
            self.assertEqual(result['indel_evidence'], ['called_alleles_only', 'original_allele_catalog'][version-1])


if __name__ == '__main__':
    unittest.main()
