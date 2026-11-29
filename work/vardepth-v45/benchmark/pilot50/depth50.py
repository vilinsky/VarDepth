"""Compute template-aware measured coverage in the same evaluation intervals as the F1 tables."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

here=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(here),str(here/'pilot47')]
from compact45 import intersect
from prepare47 import bed_records


def one(bam, lo, hi, masks):
    values=np.zeros(hi-lo, dtype=np.int32)
    cmd=['samtools','depth','-s','-q','20','-Q','20','-G','SUPPLEMENTARY',
         '-r',f'chr22:{lo+1}-{hi}',str(bam)]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        for line in p.stdout:
            _,pos,depth=line.split()
            values[int(pos)-1-lo]=int(depth)
        if p.wait():
            raise RuntimeError('samtools depth failed')
    output={}
    for name, intervals in masks.items():
        n=sum(b-a for a,b in intervals)
        total=sum(int(values[a-lo:b-lo].sum()) for a,b in intervals)
        output[name]={'bases':n,'mean_mq20_bq20':total/n if n else None}
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args();root=a.root.resolve();d=root/'study/holdout/data'
    lo,hi=json.loads((d/'INPUTS.json').read_bytes())['holdout_bed0']
    conf=bed_records(d/'confident.bed',lo,hi)
    masks={'window':[(lo,hi)],'all':conf,
           'capture':intersect(conf,bed_records(d/'capture.bed',lo,hi)),
           'outside':intersect(conf,bed_records(d/'outside.bed',lo,hi))}
    sources={m:d/(m+'.bam') for m in ('wgs','wes','hybrid','lowpass')}
    sources['wgs_measured30']=root/'measured30/study/holdout/data/wgs.bam'
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(one,bam,lo,hi,masks) for m,bam in sources.items()}
        result={m:job.result() for m,job in jobs.items()}
    (root/'DEPTH_STRATA.json').write_text(json.dumps(result,indent=2)+'\n')
