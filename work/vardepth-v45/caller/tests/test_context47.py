"""Regression tests for read-backed allele discovery and genotype reconciliation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reconcile47 as rec
from context47 import count_fragments, gap_candidates, local_context, small_key


def reads(writer, ref):
    for name, flags, insert in [('both',65,True),('both',129,True),('ref',0,False),
                                ('split',65,True),('split',129,False),('reverse',16,True)]:
        read=pysam.AlignedSegment(writer.header)
        read.query_name=name
        read.flag=flags
        read.reference_id=0
        read.reference_start=10
        read.mapping_quality=60
        read.query_sequence=ref[10:20]+('G' if insert else '')+ref[20:40]
        read.query_qualities=pysam.qualitystring_to_array('I'*len(read.query_sequence))
        read.cigartuples=[(0,10),(1,1),(0,20)] if insert else [(0,30)]
        read.set_tag('RG','r1')
        writer.write(read)


class FragmentEvidenceTest(unittest.TestCase):
    def test_cigar_gap_candidates_and_molecules(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder=Path(scratch)
            bam=folder/'reads.bam'
            ref='AACC'*30
            header={'SQ':[{'SN':'chr22','LN':len(ref)}],'RG':[{'ID':'r1','LB':'lib','SM':'S'}]}
            with pysam.AlignmentFile(bam,'wb',header=header) as out:
                reads(out,ref)
            pysam.index(str(bam))
            expected=small_key(19,'C','CG',ref)
            with pysam.AlignmentFile(bam) as data:
                options=gap_candidates(data,ref,'chr22',0,len(ref))
                result=count_fragments(data,ref,'chr22',0,len(ref),options)
            self.assertEqual(options,{expected})
            observed=result[expected]
            self.assertEqual(observed[:3],(1,2,1))
            self.assertEqual(observed[-1],1)
            self.assertEqual(observed[3],60)

    def test_repeat_coordinates(self):
        reference='GGCAAAAAATTA'
        self.assertEqual(small_key(5,'AA','A',reference),(2,'CA','C'))
        self.assertEqual(small_key(6,'A','AA',reference),(2,'C','CA'))
        self.assertGreater(local_context(reference,(2,'CA','C'))[3],5)


class PolicyTest(unittest.TestCase):
    def test_singletons_are_screened_and_minimal_changes_preserve_held_genotypes(self):
        matrix=np.zeros((6,len(rec.NAMES)),dtype=np.float32)
        catalog=[(1,'A','AC',0,0,1,1),(2,'A','AT',0,4,2,1),(3,'C','T',2,0,2,0)]
        policy={'channels':['native'],'rules':{'lowpass':{'snp':None,
                  'indel':{'add':.7,'switch':.9,'keep':.5,'margin':.1,'singleton_min':2}}}}
        matrix[:,rec.NAMES.index('native.posterior')]=np.nan
        scores=np.array([[.92,.25],[.92,.25],[.9,.3]])
        keep,adds,_,_=rec.decisions(matrix,catalog,policy,'lowpass',ranked=(matrix,scores))
        self.assertEqual(keep,{(3,'C','T'):2})
        self.assertEqual([(dose,key) for _,dose,key,_,_ in adds],[(1,(2,'A','AT'))])


class CompoundTest(unittest.TestCase):
    def test_projection_build_is_private_and_split_preserves_both_haplotypes(self):
        from split_context47 import reconstruction, private_projector
        reference='CTGGCCGATCGTACCACGTACG'
        begin=4
        ref=reference[begin:18]
        a=list(ref)
        a[1]='T' if ref[1]!='T' else 'G'
        b=list(a)
        b[10]='T' if ref[10]!='T' else 'G'
        with tempfile.TemporaryDirectory() as scratch:
            projector=private_projector(Path(scratch))
            result=reconstruction(begin,ref,(''.join(a),''.join(b)),reference,projector)
            self.assertEqual([(r[0][0],r[1]) for r in result],[(begin+1,(1,1)),(begin+10,(0,1))])
            self.assertIsNone(reconstruction(begin,ref,(''.join(a),''.join(a)),reference,projector))


class PortableInferenceTest(unittest.TestCase):
    def test_tree_prediction_handles_missing_values_and_the_full_v47_width(self):
        x=np.full((3,len(rec.NAMES)),np.nan,dtype=np.float32)
        x[0,0]=0.
        x[1,0]=1.
        model={'type':'hist','intercept':0.,'trees':[[[0,.5,False,1,2],[-1.],[1.]]]}
        np.testing.assert_allclose(rec.predict(model,x),1/(1+np.exp([1.,-1.,-1.])))

    def test_disabled_reconciliation_is_byte_identical(self):
        import json
        with tempfile.TemporaryDirectory() as scratch:
            folder=Path(scratch)
            source=folder/'old.vcf.gz'
            index=Path(str(source)+'.tbi')
            ref=folder/'reference.fa'
            source.write_bytes(b'registered VCF bytes')
            index.write_bytes(b'registered index bytes')
            ref.write_bytes(b'registered FASTA bytes')
            model=folder/'policy.json'
            policy={'schema':'vardepth-context-v1','channels':[],'features':list(rec.NAMES),
                    'rules':{'wgs2':{'snp':None,'indel':None}}}
            model.write_text(json.dumps(policy))
            table=folder/'table.npz'
            output=folder/'new.vcf.gz'
            meta={'region0':['chr22',0,100],'sample':'TEST','assay':'wgs2','channels':[],
                  'features':list(rec.NAMES),'baseline_sha256':rec.digest(source),
                  'reference_sha256':rec.digest(ref)}
            rec.save_table(table,np.empty((0,len(rec.NAMES))),[],meta)
            receipt=rec.apply(table,source,ref,model,output)
            self.assertEqual(output.read_bytes(),source.read_bytes())
            self.assertEqual(Path(str(output)+'.tbi').read_bytes(),index.read_bytes())
            self.assertEqual(receipt['output_sha256'],meta['baseline_sha256'])
