"""Run fixed decomposition-only and GC-independent GIAB context diagnostics on HG002."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from run47 import invoke, MODES, score
from rounds47 import wait_for
from export47 import sha


def main(root):
    stage=root/'study/confirm'
    d=stage/'data'
    subset_dir=root/'giab-v36';result=stage/'contexts';result.mkdir(exist_ok=True)
    registry=json.loads((subset_dir/'COMPLETE.json').read_bytes())
    use={'AllTandemRepeats','lowmappabilityall'}
    subsets={}
    for row in registry['rows']:
        if row['label'] not in use:continue
        file=subset_dir/Path(row['relative_path']).name
        if sha(file)!=row['sha256']:raise ValueError('Official GIAB mask did not match reference receipt')
        subsets[row['label']]=file
    if set(subsets)!=use:raise ValueError('Both fixed stratifications are needed')
    def ablation(mode):
        source=root/'study/split-confirm/base'/mode/'calls.vcf.gz'
        score(root,root/'base',stage,mode,'split-only',source)
    def scored(mode,method,label,source):
        vcf=stage/'base'/mode/'calls.vcf.gz' if method=='v46r' else root/'final-confirm'/(mode+'.vcf.gz') if method=='v47' else stage/method/mode/'calls.vcf.gz'
        path=result/(mode+'-'+label+'-'+method+'.json')
        if not path.exists():
            invoke([sys.executable,Path(__file__).with_name('score47.py'),'--root',stage,'--program',root/'base/benchmark',
                    '--sdf',root/'chr22.sdf','--jar',root/'package/RTG.jar','--method',method,'--coverage',mode,
                    '--source',vcf,'--subset',source,'--output',path],path.with_suffix('.log'))
    wait_for([root/'rounds/final/FREEZE.json',*(stage/'scores'/(m+'-v47.json') for m in MODES)])
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(ablation,m) for m in MODES]
        for label,source in subsets.items():
            for m in ('lowpass','wgs','hybrid'):
                for method in ('v46r','v47','deepvariant'):
                    tasks.append(pool.submit(scored,m,method,label,source))
        for task in tasks:task.result()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    main(p.parse_args().root.resolve())
