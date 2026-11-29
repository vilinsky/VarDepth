import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pysam

from test_filter_projection import FILTER, make_header
from apply44 import apply, invariant
from apply46 import run
from sparse46 import NAMES, changed_bases, probability


class SparseIndelTest(unittest.TestCase):
    def test_changed_portion_and_serialized_missing_split(self):
        self.assertEqual(changed_bases('ACT','ACAGGT'),'AGG')
        self.assertEqual(changed_bases('ACAGGT','ACT'),'AGG')
        model={'intercept':0.,'trees':[[[1,None,False,1,2],[2.],[-2.]]]}
        x=np.zeros((2,len(NAMES)),dtype=np.float32);x[0,1]=np.nan
        self.assertLess(probability(model,x)[0],.5)
        self.assertGreater(probability(model,x)[1],.5)

    def test_real_entry_points_preserve_wgs_targets_snvs_and_uncalled_genotypes(self):
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp);source=work/'source.vcf';capture=work/'capture.bed'
            capture.write_text('chr1\t11\t14\n')
            with pysam.VariantFile(source,'w',header=make_header()) as out:
                for i in range(10,16):
                    alleles=('A','C') if i==14 else ('AAA','A','AAC')
                    rec=out.new_record(contig='chr1',start=i,alleles=alleles,id='r'+str(i),qual=30)
                    rec.filter.add('LowQual'); s=rec.samples[0];s['GT']=(0,0) if i==15 else (0,1)
                    s.phased=True; s['AD']=tuple([9,8]+([2] if len(alleles)==3 else []));s['DP']=20
                    out.write(rec)
            parent=FILTER/'model45_indel.json'; policy=FILTER/'model46_sparse.json'
            wgs=work/'wgs.vcf.gz';old=work/'old.vcf.gz'
            run(source,wgs,'wgs'); apply(source,old,parent)
            self.assertEqual(old.read_bytes(),wgs.read_bytes())
            self.assertEqual(Path(str(old)+'.tbi').read_bytes(),Path(str(wgs)+'.tbi').read_bytes())
            for assay in ['wes','hybrid','lowpass']:
                bed=capture if assay!='lowpass' else None
                expected=work/(assay+'-base.vcf.gz')
                apply(source,expected,parent if bed else FILTER/'model44.json',bed)
                scores=[]
                for label,logit in [('reject',-5.),('accept',5.)]:
                    spec=json.loads(policy.read_text());spec['assays'][assay]={'intercept':logit,'trees':[],'threshold':0.5}
                    version=work/(label+assay+'.json');version.write_text(json.dumps(spec))
                    target=work/(label+assay+'.vcf.gz'); rpt=run(source,target,assay,bed,version)
                    self.assertEqual(rpt['sparse_assay'],assay)
                    with pysam.VariantFile(expected) as base,pysam.VariantFile(target) as revised:
                        original_calls=list(base); new_calls=list(revised)
                        self.assertEqual(len(new_calls),len(original_calls)); scores.append([])
                        for before,after in zip(original_calls,new_calls):
                            self.assertEqual(invariant(before),invariant(after))
                            if before.start>=14 or (bed and 11<=before.start<14):
                                self.assertEqual(list(before.filter),list(after.filter))
                            else:
                                self.assertEqual(set(after.filter),{'PASS'} if label=='accept' else {'V44LowConfidence'})
                            scores[-1].append(after.samples[0].get('V44P'))
                self.assertEqual(scores[0],scores[1])
            with self.assertRaisesRegex(ValueError,'capture BED'):
                run(source,work/'wrong.vcf.gz','wes')


if __name__=='__main__':
    unittest.main()
