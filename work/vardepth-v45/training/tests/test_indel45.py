"""Focused checks for alternate-allele evidence, comparable labels and protected low depth."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pysam

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'), str(ROOT/'filter'), str(ROOT/'filter'/'tests')]
from indel45 import FIXED, NAMES, decide, extract
from test_filter_projection import make_header
from train_indel45 import labelled, prepare


class IndelEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = json.loads((ROOT/'filter'/'model44.json').read_text())

    def test_alternate_channels_include_both_diploid_alleles_and_gt_index(self):
        with pysam.VariantFile(self.root/'test.vcf', 'w', header=make_header()) as writer:
            rec = writer.new_record(contig='chr1', start=9, alleles=('A','AT','AGG'))
            sample = rec.samples[0]
            sample['GT'] = (2, 1)
            sample['AD'] = (40, 58, 2)
            sample['AAD'] = (20, 8, 12)
            sample['GP'] = (0.05, 0.1, 0.1, 0.15, 0.55, 0.05)
            x = extract(rec, list(writer.header.samples)[0])
            self.assertEqual(x[0:2], [100, 2])
            self.assertAlmostEqual(x[2], 0.02)
            self.assertAlmostEqual(x[8], 0.55, places=5)
            self.assertAlmostEqual(x[9], 0.4, places=5)
            self.assertTrue(np.isnan(x[10]))
            sample['GT'] = (0,None)
            with self.assertRaisesRegex(ValueError,'complete'):
                extract(rec, list(writer.header.samples)[0])

    def test_guard_preserves_low_depth_other_channel_and_existing_rejections(self):
        x = np.full((5,29), np.nan)
        x[:,0] = np.log1p([9,10,30,30,30])
        aux = np.full((5,len(NAMES)), np.nan)
        aux[:,0:3] = [10,0,0]
        aux[2,4:7] = [2,1,0.5]
        aux[3,0:3] = np.nan
        base = {'trees':[], 'baseline':-15, 'calibration':{'x':[0,1],'y':[0,1]},
                'thresholds':{'high':0.51}}
        initial = np.array([True,True,True,True,False])
        got = decide(FIXED,aux,x,initial,None,base_model=base)
        self.assertEqual(got.tolist(), [True,False,True,True,False])

    def test_preparation_separates_original_allele_support_and_haplotype_labels(self):
        plain = self.root/'in.vcf'
        with pysam.VariantFile(plain,'w',header=make_header()) as writer:
            for i in range(2):
                rec = writer.new_record(contig='chr1',start=20+i,alleles=('A','AT','AGG'))
                rec.filter.add('LowQual')
                rec.samples[0]['GT'] = (0,1)
                rec.samples[0]['DP'] = 100
                rec.samples[0]['AD'] = (5,1,94)
                rec.samples[0]['GP'] = (.02,.02,.01,.01,.01,.93)
                writer.write(rec)
        source = Path(pysam.tabix_index(str(plain),preset='vcf'))
        for evidence,total,posterior in [('original',100,.02),('canonical',6,.4)]:
            dest = self.root/evidence
            prepare(source,self.model,'chr1',0,100,dest,evidence)
            with np.load(dest/'features.npz') as data:
                np.testing.assert_allclose(data['auxiliary'][:,0],total)
                np.testing.assert_allclose(data['auxiliary'][:,8],posterior,rtol=1e-4)
            with pysam.VariantFile(dest/'query.vcf.gz') as queries, \
                    pysam.VariantFile(dest/'tp.vcf.gz','wz',header=queries.header) as tp, \
                    pysam.VariantFile(dest/'fp.vcf.gz','wz',header=queries.header) as fp:
                first, second = list(queries)
                self.assertEqual(first.alleles,('A','AT'))
                tp.write(first)
                fp.write(second)
            ds = {'features':dest/'features.npz','vcfeval':dest}
            _, _, y, _, missing, schema = labelled(ds)
            self.assertEqual((y.tolist(),missing,schema),([1,0],0,evidence))
            with pysam.VariantFile(dest/'query.vcf.gz') as queries, \
                    pysam.VariantFile(dest/'fp.vcf.gz','wz',header=queries.header) as fp:
                fp.write(next(queries))
            with self.assertRaisesRegex(ValueError,'Ambiguous'):
                labelled(ds)


if __name__ == '__main__':
    unittest.main()
