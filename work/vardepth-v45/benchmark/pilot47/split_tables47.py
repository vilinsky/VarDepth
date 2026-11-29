"""Prepare allele-decomposed baselines and features for the second candidate family."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from build_tables47 import one
from run47 import MODES, invoke, score
from rounds47 import wait_for


def run(root,parent,trial,mode,evidence):
    source=parent/'base'/mode/'calls.vcf.gz'
    ready=Path(str(source)+'.filter.json')
    wait_for([ready])
    d=parent/'data';meta=json.loads((d/'INPUTS.json').read_bytes())
    start,stop=meta['holdout_bed0']
    folder=trial/'base'/mode;folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'calls.vcf.gz'
    if not Path(str(dest)+'.json').exists():
        invoke([sys.executable,root/'base/caller/split_context47.py','--source',source,'--reference',d/'chr22.fa',
                '--chrom',meta['chrom'],'--bounds',str(start),str(stop),'--out',dest],folder/'split.log')
    # build_tables47 consumes the same output name and requires its successful completion receipt.
    receipt=Path(str(dest)+'.filter.json')
    if not receipt.exists():receipt.symlink_to(Path(str(dest)+'.json'))
    if parent.name=='development':score(root,root/'base',parent,mode,'r10',dest)
    one(root,trial,mode,evidence)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--sets',nargs='+',default=['development','confirm'])
    a=p.parse_args();root=a.root.resolve()
    evidence=('glimpse','glimpse-flat','pileup','pileup2','freebayes')
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[]
        for name in a.sets:
            parent=root/'study'/name;trial=root/'study'/('split-'+name)
            (trial/'tables').mkdir(parents=True,exist_ok=True);(trial/'base').mkdir(exist_ok=True)
            for n in ('raw','evidence','data'):
                link=trial/n
                if not link.exists():link.symlink_to(parent/n,target_is_directory=True)
            jobs.extend(pool.submit(run,root,parent,trial,m,evidence) for m in MODES)
        for job in jobs:job.result()
