"""Run the frozen v45 and v46 assay-specific filters on exactly the same sensitivity VCF."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from compact45 import digest, save


def run(command, log):
    started = time.monotonic()
    with log.open('w') as out:
        subprocess.run(list(map(str,command)),stdout=out,stderr=subprocess.STDOUT,check=True)
    return time.monotonic()-started


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    sensitive = args.out/'sensitivity.vcf.gz'
    selection = [sys.executable,args.parent/'select_calls42.py','--profile','sensitivity',
                 '--source',args.raw,'--output',sensitive]
    run(selection,args.out/'selection.log')
    bed = args.mode in ('wes','hybrid')
    if bed and not args.capture:
        raise ValueError('Capture BED required for target assays')
    parent_model = 'model44.json' if args.mode=='lowpass' else 'model45_indel.json'
    policies = {
        'v45':[args.parent/'fast45.py','--model',args.parent/parent_model],
        'v46':[args.candidate/'apply46.py','--assay',args.mode],
    }
    if bed:
        policies['v45'] += ['--indel-regions',args.capture]
        policies['v46'] += ['--capture',args.capture]
    if args.legacy:
        policies['v44'] = [args.legacy/'apply44.py','--model',args.legacy/'model44.json']
    results = {}
    for name,command in policies.items():
        dest = args.out/(name+'.vcf.gz')
        seconds = run([sys.executable,*command,'--source',sensitive,'--output',dest],args.out/(name+'.log'))
        receipt = json.loads(Path(str(dest)+'.filter.json').read_text())
        if not receipt['success'] or receipt['output_sha256']!=digest(dest):
            raise ValueError('Incomplete filter output')
        results[name] = {'wall_seconds':seconds,'sha256':receipt['output_sha256'],
                         'genotype_invariant_sha256':receipt['invariant_sha256']}
    if args.mode=='wgs' and results['v46']['sha256']!=results['v45']['sha256']:
        raise ValueError('WGS bytes differ between v45 and v46')
    save(args.out/'filter-complete.json',{'mode':args.mode,'raw_sha256':digest(args.raw),
         'sensitivity_sha256':digest(sensitive),'v46_model_sha256':digest(args.candidate/'model46_sparse.json'),
         'methods':results})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('lowpass','hybrid','wes','wgs'),required=True)
    for key in ('parent','candidate','raw','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--capture',type=Path)
    p.add_argument('--legacy',type=Path,help='Optional v44 article filter path, e.g. for WES regression')
    main(p.parse_args())
