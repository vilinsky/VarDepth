"""Prepare the same truth-free features once per registered sample and coverage."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from run47 import invoke, MODES


def one(root,study,mode,kinds):
    data=study/'data'
    baseline=study/'base'/mode/'calls.vcf.gz'
    native=study/'raw'/mode/'calls.vcf.gz'
    sources={name:study/'evidence'/mode/name/'calls.vcf.gz' for name in kinds}
    conditions=[study/'base'/mode/'calls.vcf.gz.filter.json',*(p.parent/'complete.json' for p in sources.values())]
    until=time.monotonic()+3600
    while not all(p.exists() for p in conditions):
        if time.monotonic()>until:raise RuntimeError(f'Waiting for {mode} inputs expired')
        time.sleep(3)
    done=study/'tables'; output=done/(mode+'.npz')
    if output.exists():return
    meta=json.loads((data/'INPUTS.json').read_bytes())
    start,end=meta['holdout_bed0']
    args=[sys.executable,root/'base/caller/reconcile47.py','prepare','--baseline',baseline,'--bam',data/(mode+'.bam'),
          '--reference',data/'chr22.fa','--sample',meta['sample'],'--chrom',meta['chrom'],'--assay',mode,
          '--begin',str(start),'--end',str(end),'--out',output,'--evidence','native='+str(native)]
    if mode in ('wes','hybrid'):args+=['--capture',data/'capture.bed']
    for name,path in sources.items():args+=['--evidence',name+'='+str(path)]
    invoke(args, done/(mode+'.log'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--sets',nargs='+',default=['development','confirm','audit'])
    p.add_argument('--kinds',nargs='+',default=['glimpse','glimpse-flat','pileup','pileup2','freebayes'])
    a=p.parse_args();root=a.root.resolve(); failures=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs={}
        for sample in a.sets:
            study=root/'study'/sample;(study/'tables').mkdir(exist_ok=True)
            for mode in MODES if sample!='audit' else ('lowpass','wgs','wes','hybrid'):
                jobs[pool.submit(one,root,study,mode,a.kinds)]=(sample,mode)
        for done in as_completed(jobs):
            try:done.result()
            except Exception as error:
                failures.append(jobs[done]);print('Failed',jobs[done],error,flush=True)
            else:print('Finished',jobs[done],flush=True)
    if failures:raise RuntimeError(f'Feature tables failed for {failures}')
