"""Capture active targeted45 outputs and evaluate a BED-scoped learned filter without rerunning filters."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import compact45
import targeted45 as target

NAMES = ['corrected.vcf.gz', 'corrected.vcf.gz.filter.json', 'corrected_trained.vcf.gz',
         'corrected_trained.vcf.gz.filter.json','truth-GT.vcf.gz','truth-GT.vcf.gz.tbi','evaluate.bed']


def capture(args):
    args.cache.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    while True:
        for src in args.pilot.iterdir():
            parts=src.name.split('-')
            if len(parts)!=3 or parts[0] not in ('hybrid','wes') or parts[1] not in target.CHROMS or not src.is_dir():
                continue
            folder=args.cache/src.name
            folder.mkdir(exist_ok=True)
            for name in NAMES:
                try:
                    os.link(src/name,folder/name)
                except (FileExistsError,FileNotFoundError):
                    pass
        if (args.pilot/'results.json').exists() or time.monotonic()-started>=args.seconds:
            return
        time.sleep(.3)


def evaluate(args):
    sys.path.insert(0,str(target.FILTER))
    from regions45 import IndelRegions, RULE
    primary=json.loads((args.pilot/'results.json').read_text())
    if not primary['pilot_parity']['exact_match']:
        raise ValueError('Target assay lacks the primary PASS-genotype parity check')
    regions=IndelRegions(args.capture)
    if regions.sha256!=primary['plan']['capture_sha256']:
        raise ValueError('Use the exact capture BED from the target benchmark')
    if Path(primary['plan']['reference_sdf']).resolve()!=args.sdf.resolve():
        raise ValueError('Use the same RTG reference as the target benchmark')
    command=[args.java,'-Xmx'+args.java_memory,'-jar',args.rtg_jar] if args.rtg_jar else [args.rtg]
    cases=primary['per_chromosome']; done=[]; missing=[]
    for case in cases:
        assay,chrom=case['assay'],case['chrom']
        cache_dirs=sorted(args.cache.glob(f'{assay}-{chrom}-*'))
        complete=[d for d in cache_dirs if all((d/n).is_file() for n in NAMES)]
        if not complete:
            missing.append({'assay':assay,'chrom':chrom,'reason':'Full emitted rows unavailable in captured running job'})
            continue
        for path in complete:
            if (compact45.digest(path/'truth-GT.vcf.gz')==case['truth_pass_gt_sha256'] and
                compact45.digest(path/'evaluate.bed')==case['mask_sha256']):
                break
        else:
            raise ValueError(f'No captured directory has the recorded truth and mask for {assay} {chrom}')
        with tempfile.TemporaryDirectory(dir=args.cache,prefix='.scoped-') as tmp:
            work=Path(tmp); compact45.CHROM=chrom
            receipts={}
            for name,model_key in [('corrected','base_sha256'),('corrected_trained','trained_sha256')]:
                full=path/(name+'.vcf.gz')
                report=json.loads((path/(name+'.vcf.gz.filter.json')).read_text())
                if not report['success'] or report['output_sha256']!=compact45.digest(full) or report['model_sha256']!=primary['plan'][model_key]:
                    raise ValueError('Captured filtered output or model differs from receipt')
                if compact45.evaluation_view(full,work/(name+'.vcf.gz'))!=case['query_pass_gt_sha256'][name]:
                    raise ValueError('Captured GT decisions differ from the completed assay')
                receipts[name]=report
            if any(receipts['corrected'][k]!=receipts['corrected_trained'][k] for k in ('invariant_sha256','source_sha256')):
                raise ValueError('Genotype invariants or original inputs differ')
            merged=work/'combined.bcf'
            n=target.merge_filtered(path/'corrected.vcf.gz',path/'corrected_trained.vcf.gz',regions,merged,chrom)
            if n!=case['candidate_context_records']:
                raise ValueError('Captured row count differs from original targeted run')
            query=work/'scoped-gt.vcf.gz'
            result_hash=compact45.evaluation_view(merged,query)
            match=next((m for m,h in case['query_pass_gt_sha256'].items() if h==result_hash),None)
            if match is None:
                dest=work/'vcfeval'
                target.execute(command+['vcfeval','--baseline',path/'truth-GT.vcf.gz','--calls',query,'--template',args.sdf,
                          '--evaluation-regions',path/'evaluate.bed','--threads',str(args.threads),'--no-roc',
                          '--output-mode','split','--output',dest],work/'rtg.log')
                result=target.read_counts(dest)
            else:
                result=case['results'][match]
            done.append({'assay':assay,'chrom':chrom,'assessed_bp':case['assessed_bp'],'row_count':n,
                         'scoped_query_gt_sha256':result_hash,'same_as_previous_query':match,'results':result})
        print(f'Completed scoped {assay} {chrom}',flush=True)
    lookup={(c['assay'],c['chrom']):c for c in cases}
    measured=[lookup[(d['assay'],d['chrom'])] for d in done]
    paired = [dict(row, results={**row['results'], target.SCOPED:extra['results']})
              for row,extra in zip(measured,done)]
    original = target.aggregate(paired, (*target.METHODS,target.SCOPED))
    summary={'selection':'Exploratory capture-only policy selected after the primary chr20 comparison.',
             'capture_sha256':regions.sha256,'scope_rule':RULE,'primary_results_sha256':compact45.digest(args.pilot/'results.json'),
             'primary_parity_verified':True,'script_sha256':compact45.digest(Path(__file__)), 'paired_results':original,
             'cases':done,'missing':missing,'all_requested_cases_measured':len(done)==len(cases)}
    if args.output.exists():
        raise FileExistsError(args.output)
    compact45.save(args.output,summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    cap=sub.add_parser('capture')
    for name in ['pilot','cache']:
        cap.add_argument('--'+name,type=Path,required=True)
    cap.add_argument('--seconds',type=float,default=3600)
    cmp=sub.add_parser('evaluate')
    for name in ['pilot','cache','capture','sdf','output']:
        cmp.add_argument('--'+name,type=Path,required=True)
    cmp.add_argument('--rtg',default='rtg')
    cmp.add_argument('--rtg-jar',type=Path)
    cmp.add_argument('--java',default='java')
    cmp.add_argument('--java-memory',default='2g')
    cmp.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    if args.action=='capture':
        capture(args)
    else:
        evaluate(args)


if __name__=='__main__':
    main()
