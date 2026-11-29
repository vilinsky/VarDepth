"""Representation, phase, missing evidence, and boundary regressions for regional v51."""
from argparse import Namespace
from collections import Counter
from pathlib import Path
import random
import sys
import tempfile
import unittest

import pysam

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from indel51 import assembly_choice, compact, compact_row, drop_duplicates, run
from assembly50 import Proposal


class IndelSpecificityTest(unittest.TestCase):
    def setUp(self):
        self.seq='CGAAACTAGGATCCGTCAGTAAAGTC'
        self.header=pysam.VariantHeader()
        self.header.contigs.add('chr22',length=len(self.seq))
        for name,count,typ in [('GT',1,'String'),('PS',1,'Integer'),('AD','R','Integer'),('GQ',1,'Integer')]:
            self.header.formats.add(name,count,typ,name)
        self.header.info.add('VD51',1,'String','Source')
        self.header.info.add('VD51POS',1,'Integer','Original POS')
        self.header.add_sample('sample')

    def row(self,start,alleles,gt):
        r=self.header.new_record(contig='chr22',start=start,alleles=alleles)
        r.filter.add('PASS')
        r.samples[0]['GT']=gt
        return r

    def test_both_diploid_sequences_survive_joint_relocation(self):
        rng=random.Random(51)
        seq='GT'+'AAC'*48+'ATTTGC'
        for _ in range(500):
            start=rng.randrange(1,len(seq)-14)
            ref=seq[start:start+rng.randrange(1,12)]
            inner=rng.randrange(len(ref))
            alt=ref[:inner]+'A'+ref[inner:]
            alleles=(ref,alt,ref[:inner]+'AC'+ref[inner:])
            pos,trim=compact(start,alleles,seq,True)
            self.assertEqual(compact(pos,trim,seq,True),(pos,trim))
            for before,after in zip(alleles,trim):
                self.assertEqual(seq[:start]+before+seq[start+len(ref):],
                                 seq[:pos]+after+seq[pos+len(trim[0]):])

    def test_selected_alleles_keep_phase_order_and_depths(self):
        r=self.row(2,('AAACT','AAAAGCT','AAAACT','AACT'),(3,2))
        r.samples[0]['AD']=(4,1,7,13)
        r.samples[0]['PS']=31
        r.samples[0].phased=True
        v=compact_row(r,self.header,self.seq,(0,len(self.seq)),3)
        self.assertNotEqual(v.alleles,r.alleles)
        self.assertEqual(v.samples[0]['GT'],(2,1))
        self.assertEqual(v.samples[0]['AD'],(4,7,13))
        self.assertEqual((v.samples[0].phased,v.samples[0]['PS']),(True,31))
        self.assertEqual(v.info['VD51POS'],r.pos)

    def test_window_edge_and_opposite_known_phase(self):
        r=self.row(3,('A','AA'),(0,1))
        self.assertIs(compact_row(r,self.header,self.seq,(3,20),2),r)
        t=self.row(3,('A','AA'),(1,0))
        for rec in (r,t):
            rec.samples[0]['PS']=31
            rec.samples[0].phased=True
        self.assertEqual(len(drop_duplicates([r,t],Counter())),2)
        t.samples[0]['GT']=(0,1)
        self.assertEqual(len(drop_duplicates([r,t],Counter())),1)

    def test_missing_assembly_coverage_cannot_vote_reference(self):
        alt=Proposal([1],frozenset({('A','AA')}),0,0,0)
        absent=Proposal([],frozenset({('A','A')}),0,0,0)
        for cycle in range(6,11):
            self.assertEqual(assembly_choice(cycle,[alt,absent,absent]),0)

    def test_normal_entry_point_keeps_unrelated_contigs_and_boundary(self):
        with tempfile.TemporaryDirectory() as scratch:
            d=Path(scratch);fa=d/'ref.fa'
            fa.write_text('>chr22\n'+self.seq+'\n')
            pysam.faidx(str(fa))
            h=pysam.VariantHeader()
            for chrom in ('chr1','chr22','chrX'):
                h.contigs.add(chrom,length=len(self.seq))
            h.formats.add('GT',1,'String','GT')
            h.add_sample('sample')
            src=d/'input.vcf.gz'
            with pysam.VariantFile(src,'wz',header=h) as out:
                for chrom,start,ref,alt in [('chr1',2,'A','G'),('chr22',3,'A','AA'),
                                           ('chr22',9,'GATCC','GATTCC'),('chrX',2,'A','G')]:
                    r=out.new_record(contig=chrom,start=start,alleles=(ref,alt))
                    r.samples[0]['GT']=(0,1)
                    r.filter.add('PASS')
                    out.write(r)
            pysam.tabix_index(str(src),preset='vcf')
            args=Namespace(out=d/'calls',base=src,sample='sample',cycle=3,assay='wgs30',
                           chrom='chr22',bounds=(3,20),reference=fa)
            run(args)
            with pysam.VariantFile(args.out/'calls.vcf.gz') as out:
                records=list(out)
                self.assertEqual([r.chrom for r in records],['chr1','chr22','chr22','chrX'])
                self.assertEqual(records[1].start,3)
                self.assertEqual(len(records[2].ref),1)
                self.assertEqual(len(list(out.fetch('chr22',3,20))),2)
            with self.assertRaises(FileExistsError):
                run(args)


if __name__=='__main__':
    unittest.main()
