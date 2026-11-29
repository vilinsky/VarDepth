"""Regression cases for evidence-free vetoes, replacement boundaries and assay routing."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
import unittest

import pysam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assembly50 import ref_track, run


class AssemblyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.seq = 'ACGT' * 70
        self.fa = self.root / 'reference.fa'
        self.fa.write_text('>chr22\n' + self.seq + '\n')
        pysam.faidx(str(self.fa))
        self.header = pysam.VariantHeader()
        self.header.contigs.add('chr22', length=len(self.seq))
        for key, count, typ in [('GT', 1, 'String'), ('GQ', 1, 'Integer'), ('DP', 1, 'Integer'),
                                ('AD', 'R', 'Integer'), ('PS', 1, 'Integer')]:
            self.header.formats.add(key, count, typ, key)
        self.header.info.add('END', 1, 'Integer', 'Last reference base in a block')
        self.header.add_sample('S1')
        self.bam = self.root / 'reads.bam'
        with pysam.AlignmentFile(self.bam, 'wb', header={'HD': {'VN': '1.6', 'SO': 'coordinate'},
                'SQ': [{'SN': 'chr22', 'LN':len(self.seq)}], 'RG':[{'ID':'one','SM':'S1'}]}):
            pass
        pysam.index(str(self.bam))

    def vcf(self, name, rows):
        path = self.root / (name + '.vcf.gz')
        with pysam.VariantFile(path, 'wz', header=self.header) as f:
            for pos, alleles, gt, end in rows:
                row = self.header.new_record(contig='chr22', start=pos, stop=end or (pos+len(alleles[0])), alleles=alleles)
                if end:
                    row.stop = end
                row.filter.add('PASS')
                s = row.samples[0]
                s['GT'], s['DP'], s['GQ'] = gt, 26, 50
                if any(gt):
                    s['AD'] = (12, 14)
                    s['PS'] = 1
                    s.phased = True
                f.write(row)
        pysam.tabix_index(str(path), preset='vcf')
        return path

    def inputs(self):
        flank = (10, (self.seq[10], 'A'), (0, 1), None)
        bad = (42, (self.seq[42:44], self.seq[42]), (0, 1), None)
        novel = (81, (self.seq[81], 'T'), (0, 1), None)
        unsupported = (109, (self.seq[109:111], self.seq[109]), (0, 1), None)
        base = self.vcf('baseline',[flank, bad, unsupported])
        gt = self.vcf('gt',[novel])
        st = self.vcf('st',[novel])
        ref = self.vcf('gref',[(39,(self.seq[39],'<NON_REF>'),(0,0),50)])
        sref = self.vcf('sref',[(39,(self.seq[39],'<NON_REF>'),(0,0),50)])
        return Namespace(assay='wgs30',sample='S1',chrom='chr22',bounds=[25,145],cycles=[1,10],
                         base=base,out=self.root/'results',reference=self.fa,bam=self.bam,
                         gatk=gt,gatk_reference=ref,strelka=st,strelka_reference=sref)

    def test_reference_requires_coverage_and_both_alleles_are_copied(self):
        a = self.inputs()
        t = ref_track(a.gatk_reference,'S1','chr22',25,145)
        self.assertEqual(t[43-25], 50)
        self.assertEqual(t[110-25], 0)
        run(a)
        for cycle, expected in [(1,[10,109]),(10,[10,81,109])]:
            with pysam.VariantFile(a.out/f'cycle{cycle}.vcf.gz') as calls:
                rows=list(calls)
            self.assertEqual([r.start for r in rows],expected)
            self.assertTrue(rows[0].samples[0].phased)
            self.assertEqual(rows[-1].samples[0]['GT'],(0,1))
            if cycle==10:
                self.assertEqual(rows[1].samples[0]['GT'],(0,1))
                self.assertFalse(rows[1].samples[0].phased)
                self.assertNotIn('PS',rows[1].samples[0])
                self.assertIn('VD50',rows[1].info)

    def test_protected_modes_and_atomic_failure(self):
        a=self.inputs()
        for m in ('wes','hybrid','lowpass'):
            a.assay, a.out, a.cycles = m, self.root/m, [2]
            run(a)
            for ext in ('','.tbi'):
                self.assertEqual(Path(str(a.base)+ext).read_bytes(),
                                 (a.out/('cycle2.vcf.gz'+ext)).read_bytes())
            with self.assertRaises(FileExistsError):
                run(a)
        a.out, a.sample = self.root/'bad', 'wrong'
        with self.assertRaises(ValueError):
            run(a)
        self.assertFalse(a.out.exists())


if __name__ == '__main__':
    unittest.main()
