"""Score completed, immutable predictions in the independent assembly confidence intervals."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

from stage_public import HERE,PROJECT,OUT,PROTOCOL,REF
from routed import route

BENCH=PROJECT/'work/vardepth-v45/benchmark';sys.path.insert(0,str(BENCH/'pilot51'))
from symmetric import normalized

def norm(src,dst):
    if not Path(str(dst)+'.tbi').exists():normalized(src,dst,REF)

def score(label,case,sources):
    sample=case.rsplit('-',1)[0];study=HERE/'study'/case;evaluation=HERE/'evaluation'/case
    data=evaluation/'data';out=OUT/'external'/case/label;out.mkdir(parents=True,exist_ok=True)
    norm(data/'unsorted-truth.vcf.gz',data/'truth.vcf.gz')
    normalized_files={}
    def measure(method,vcf):
        dest=out/(method+'.json')
        if dest.is_file():return
        subprocess.run([sys.executable,BENCH/'pilot47/score47.py','--root',evaluation,'--program',BENCH,'--sdf',REF.parent/'chr22.sdf',
            '--jar',PROJECT/'work/neural-v03/bin/rtg-tools-3.13/RTG.jar','--source',vcf,'--coverage',label,'--method','quilt2' if method=='QUILT2' else method,'--output',dest,
            '--keep-errors',evaluation/'rtg'/label/method],check=True)
    for name,src in sources:
        if not src.is_file() or not Path(str(src)+'.tbi').exists():continue
        normalized_files[name]=dst=evaluation/'normalized'/label/(name+'.vcf.gz');dst.parent.mkdir(parents=True,exist_ok=True)
        norm(src,dst);measure(name,dst)
    if label=='hybrid' and {'GLIMPSE2','DeepVariant-WES'}<=set(normalized_files):
        name='DeepVariant-WES-plus-GLIMPSE2';combined=evaluation/'normalized'/label/(name+'.vcf.gz')
        if not Path(str(combined)+'.tbi').exists():
            counts=route(normalized_files['DeepVariant-WES'],normalized_files['GLIMPSE2'],data/'capture.bed',combined,sample)
            (out/'route-counts.json').write_text(json.dumps(counts,indent=2)+'\n')
        measure(name,combined)

def one(case,modes):
    st=HERE/'study'/case
    for m in modes:
        sources=[('VarDepth-v51',st/'v51'/m/'calls.vcf.gz'),('GLIMPSE2',st/'evidence'/m/'glimpse/calls.vcf.gz'),
                 ('DeepVariant-'+('WES' if m=='wes' else 'WGS'),st/'deepvariant'/m/'calls.vcf.gz'),
                 ('QUILT2',st/'quilt2'/m/'calls.vcf.gz')]
        if m=='hybrid':sources+=[('DeepVariant-WES',st/'deepvariant/wes/calls.vcf.gz'),
                                 ('DeepVariant-WES-on-merged',st/'deepvariant/hybrid-wes-preset/calls.vcf.gz')]
        score(m,case,sources)
    print(case,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sets',nargs='+',default=[f'{s}-{n}' for n in (1,2) for s in PROTOCOL['external_donors']]);p.add_argument('--modes',nargs='+',default=['hybrid','wes','lowpass','wgs']);p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
    os.environ['PATH']='/usr/local/opt/openjdk@17/bin:'+os.environ['PATH']
    with ThreadPoolExecutor(a.jobs) as pool:
        for f in as_completed([pool.submit(one,c,a.modes) for c in a.sets]):f.result()
