"""Measure true regional 30x on the untouched sample, using identical templates for all WGS callers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from study50 import PILOTS, digest, read, wait_for, write, study_wgs, counts, paired, pair_values
sys.path.insert(0, str(PILOTS/'pilot49'))
from assemblies50 import one as assembly
from controls49 import split_study, make_v47, make_v48
from evidence47 import main as evidence
from prepare_hg003 import depth
from run47 import native, comparators, invoke

SEED = 5050


def prepare(parent, root):
    if (root/'study/holdout/READY').exists():
        return
    source=parent/'study/holdout/data'
    meta=read(source/'INPUTS.json')
    if meta['sample']!='HG006' or meta['holdout_bed0']!=[41000000,45000000]:
        raise ValueError('Unexpected held-out sample or window')
    original_depth=meta['mean_mq20_bq20_depth']['wgs']
    fraction=min(1.,30./original_depth)
    if fraction>=1.:
        raise ValueError('The original input has less than the requested coverage')
    root.mkdir(exist_ok=True)
    st=root/'study/holdout'
    d=st/'data'
    d.mkdir(parents=True,exist_ok=True)
    for n in ('scores','errors','tables'):
        (st/n).mkdir(exist_ok=True)
    for n in ('base','package','reference','chr22.sdf','callenv','fullref','strelka','strelka.tar.bz2'):
        if not (root/n).exists():
            (root/n).symlink_to(parent/n)
    for basename in ('chr22.fa','chr22.fa.fai','chr22.dict','chr22.b38.gmap.gz','truth.vcf.gz','truth.vcf.gz.tbi',
                     'test.bed','confident.bed','capture.bed','outside.bed','panel.bcf','panel.bcf.csi','PANEL.json'):
        if not (d/basename).exists():
            os.link(source/basename,d/basename)
    plan={'sample':'HG006','region_bed0':meta['holdout_bed0'],'nominal_set':'public PCR-free 30x',
          'original_depth':original_depth,'target_depth':30,'seed':SEED,'fraction':fraction,
          'rule':'One deterministic template subsample at 30 / measured depth, no truth or F1 inspection.',
          'primary':'This measured 30x aliquot','secondary':'Unmodified nominal 30x source',
          'timestamp_utc':datetime.now(timezone.utc).isoformat(),'reference_policy':'same three-sample v50 freeze'}
    if not (root/'PLAN.json').exists():
        write(root/'PLAN.json',plan)
    bam=d/'wgs.bam'
    if not Path(str(bam)+'.bai').exists():
        invoke(['samtools','view','--no-PG','-b','--subsample-seed',str(SEED),'--subsample',
                format(fraction,'.12g'),'-o',bam,source/'wgs.bam'],st/'subsample.log')
        invoke(['samtools','quickcheck',bam],st/'subsample.log')
        invoke(['samtools','index',bam],st/'subsample.log')
    actual=depth(bam,meta['holdout_bed0'])[0]
    if abs(actual-30)>0.5:
        raise ValueError(f'Unexpected retained coverage: {actual}')
    data={**meta,'sources':{'wgs':meta['sources']['wgs']},'actual_mix':False,
          'mean_mq20_bq20_depth':{'wgs':actual},'downsampling':plan,
          'parent_bam_sha256':meta['data_sha256']['wgs.bam'],
          'data_sha256':{n.name:digest(n) for n in d.iterdir() if n.is_file() and n.name!='INPUTS.json'}}
    write(d/'INPUTS.json',data)
    (st/'READY').touch()


def finish(parent, root, study):
    wait_for([parent/'freeze/FREEZE.json'])
    lock=read(parent/'freeze/FREEZE.json')
    if digest(parent/'freeze/DEVELOPMENT.json')!=lock['dev_sha256'] or any(
            digest(parent/'base'/name)!=sha for name,sha in lock['code_sha256'].items()):
        raise ValueError('Candidate differs from development freeze')
    n=lock['cycle']
    res=study_wgs(root,'holdout',[n])
    winner=f'c{n:02d}'
    stats={}
    for m in ('v48','deepvariant','gatk','strelka'):
        stats[m]={}
        for cls in ('SNP','indel'):
            a,meta=counts(study,'wgs',winner,'all',cls)
            b,ctrl=counts(study,'wgs',m,'all',cls)
            if meta['mask']!=ctrl['mask'] or any(meta[k]!=ctrl[k] for k in ('reference_sha256','engine_sha256','truth_sha256')):
                raise ValueError('Mismatched paired score')
            stats[m][cls]=paired(a,b)
            if stats[m][cls]:
                stats[m][cls].pop('one_sided_lower_adjusted_18',None)
    reps={m:pair_values(read(study/'tandem'/(m+'.json'))['metrics']['all']) for m in res}
    write(root/'RESULT.json',{'cycle':n,'wgs':res,'paired':stats,'tandem':reps,
          'point_target_vs_deepvariant':{c:res[winner][c]['f1']>=res['deepvariant'][c]['f1'] for c in ('snp','indel')},
          'inputs':read(study/'data/INPUTS.json'),'window_and_depth_plan':read(root/'PLAN.json'),
          'policy_sha256':digest(parent/'freeze/FREEZE.json'),'extra_runner_sha256':digest(Path(__file__))})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('stage',choices=('prepare','assemblies','dv','evidence','native','v48','score'))
    a=p.parse_args()
    parent=a.parent.resolve()
    root=parent/'measured30'
    study=root/'study/holdout'
    if a.stage=='prepare':
        prepare(parent,root)
        sys.exit(0)
    wait_for([study/'READY'])
    if a.stage=='assemblies':
        with ThreadPoolExecutor(max_workers=2) as pool:
            for f in [pool.submit(assembly,root,'holdout',m,c) for m,c in [('gatk','20-21'),('strelka','22-23')]]:
                f.result()
    elif a.stage=='dv':
        wait_for([parent/'study/holdout/deepvariant/wgs/complete.json'])
        comparators(root,root/'base',study,'deepvariant',['wgs'],'13-17',keep_errors=True)
    elif a.stage=='native':
        native(root,root/'base',study,'wgs','18-19')
    elif a.stage=='evidence':
        evidence(root,['holdout'],['glimpse','glimpse-flat','pileup','pileup2','freebayes'],['wgs'])
    elif a.stage=='v48':
        split=split_study(root,study)
        make_v47(root,study,split,'wgs')
        make_v48(root,study,split,'wgs','v48',root/'package/v48-policy.json',keep_errors=True)
    elif a.stage=='score':
        finish(parent,root,study)
