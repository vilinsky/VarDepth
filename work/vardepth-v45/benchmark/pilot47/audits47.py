"""Collect per-site diagnostic evidence for RTG FP/FN and export aggregates only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from run47 import invoke, MODES


def one(root,study,mode,method):
    stage=study/'audit'
    stage.mkdir(exist_ok=True)
    scores=study/'scores'/(mode+'-'+method+'.json')
    raw=study/'raw'/mode/'calls.vcf.gz';data=study/'data'
    ops=[root/'base/benchmark/audit_context47.py','--comparison',scores,'--errors',study/'errors'/(mode+'-'+method)/'all',
         '--bam',data/(mode+'.bam'),'--reference',data/'chr22.fa','--panel',data/'panel.bcf','--native',raw,
         '--out',stage/(mode+'-'+method+'.json')]
    for channel in ('glimpse','glimpse-flat','pileup','pileup2','freebayes'):
        af=study/'evidence'/mode/channel
        limit=time.monotonic()+2700
        while not (scores.exists() and (af/'complete.json').exists()):
            if time.monotonic()>limit:raise TimeoutError(f'Audit input missing {mode} {channel}')
            time.sleep(4)
        ops+=['--evidence',channel+'='+str(af/'calls.vcf.gz')]
    if not (stage/(mode+'-'+method+'.json')).exists():
        invoke([sys.executable,*ops],stage/(mode+'-'+method+'.log'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--set',required=True)
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--modes',nargs='+',default=MODES)
    a=p.parse_args();root=a.root.resolve()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(one,root,root/'study'/a.set,m,k) for m in a.modes for k in a.methods]
        for job in jobs:job.result()
