"""Record depth for each exact confidence mask and all six assays."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from run47 import MODES


def profile(data,common):
    data=Path(data)
    meta=json.loads((data/'INPUTS.json').read_bytes())
    common.CHROM=meta['chrom'];common.BEGIN,common.END=meta['holdout_bed0']
    parser=argparse.Namespace(confident=data/'confident.bed', capture=data/'capture.bed', outside=data/'outside.bed')
    with tempfile.TemporaryDirectory(dir=data.parent) as tmp:
        directory=Path(tmp)
        masks=common.make_masks(parser,directory)
        points={}
        for band in masks:
            points[band]=tuple(int(v) for line in (directory/(band+'.bed')).read_text().splitlines()
                               for v in line.split()[1:3])
        sums={band:[0]*len(MODES) for band in masks}
        has_read={band:[0]*len(MODES) for band in masks}
        totals={band:0 for band in masks}
        coordinate=f'{common.CHROM}:{common.BEGIN+1}-{common.END}'
        cmd=['samtools','depth','-aa','-q','20','-Q','20','-r',coordinate,*(data/(mode+'.bam') for mode in MODES)]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as task:
            for line in task.stdout:
                _,p,*depths=line.split()
                pos=int(p)-1
                if not bisect_right(points['all'],pos)%2:continue
                row=tuple(map(int,depths))
                for band,index in points.items():
                    if band!='all' and not bisect_right(index,pos)%2:continue
                    totals[band]+=1
                    for i,d in enumerate(row):
                        sums[band][i]+=d
                        has_read[band][i]+=d>0
            if task.wait():raise subprocess.CalledProcessError(task.returncode,cmd)
        for band,result in masks.items():
            size=totals[band]
            if size!=result['bases']:raise ValueError('Depth rows do not match mask bases')
            result['assays']={mode:{'mean_depth':total/size,'covered_fraction':covered/size,'bases':size}
                             for mode,total,covered in zip(MODES,sums[band],has_read[band])}
    return {'sample':meta['sample'],'region_bed0':[common.CHROM,common.BEGIN,common.END],
            'masks':masks,'definition':'Aligned depth from samtools depth -aa -q 20 -Q 20 with ordinary exclusions, not the fragment evidence depth.',
            'version':subprocess.check_output(['samtools','--version']).splitlines()[0].decode('ascii')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    sys.path.insert(0,str(root/'base/benchmark'));import compact45
    for name in ('audit','development','confirm'):
        study=root/'study'/name; record=profile(study/'data',compact45)
        path=study/'DEPTHS.json'
        compact45.save(path,record)
