"""Select a balanced indel swap budget on the two original HG005 genomic calibration windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

import pysam

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'filter'));sys.path.insert(0,str(REPO/'benchmark'))
import compact45 as c
from apply46r import BLOCK, BUDGETS, parent_filter, rank_calls, write_calls
from sparse46 import ASSAYS
from indel_errors45 import count_metrics
from targeted45 import read_counts


def score(args, query, mask, chrom,start,end,directory):
    directory.mkdir();dest=directory/'rtg'
    c.run([args.java,'-Xmx700m','-jar',args.rtg_jar,'vcfeval','--threads','1','--no-roc','--output-mode','split',
           '--region',f'{chrom}:{start-49999}-{end+50000}','-b',args.truth,'-c',query,'-e',mask,'-t',args.sdf,'-o',dest],directory/'run.log')
    return read_counts(dest)['short_indels_1_50']


def evaluate(args,raw,assay,chrom,start,end,folder,budgets,final=False):
    folder.mkdir();source=folder/'sensitivity.vcf.gz';parent=folder/'parent.vcf.gz';capture=args.capture if assay!='lowpass' else None
    with pysam.VariantFile(raw) as f,pysam.VariantFile(source,'wz',header=f.header) as w:
        if list(f.header.samples)!=['HG005'] or 'V42OF' not in f.header.info:raise ValueError('HG005 sensitivity source required')
        # Score on complete aligned bins, including the first and last partial assessment bins.
        lo=min(start-50_000,(start//BLOCK)*BLOCK);hi=max(end+50_000,((end+BLOCK-1)//BLOCK)*BLOCK)
        for rec in f.fetch(chrom,lo,hi):w.write(rec)
    receipt=parent_filter(source,parent,assay,capture);c.CHROM,c.BEGIN,c.END=chrom,start,end
    confident=c.intervals(args.confident);targets=c.intervals(args.capture);outside=[];cursor=start
    # Include ±100 bp from targets immediately beyond the evaluation window too.
    c.BEGIN,c.END=start-100,end+100
    for a,b in c.intervals(args.capture):
        a=max(start,a-100);b=min(end,b+100)
        if cursor<a:outside.append((cursor,a))
        cursor=max(cursor,b)
    if cursor<end:outside.append((cursor,end))
    c.BEGIN,c.END=start,end
    all_masks={'all':confident,'outside':c.intersect(confident,outside),'capture':c.intersect(confident,targets)}
    strata=(('all','outside','capture') if final and capture else ('outside',) if assay=='hybrid' else ('all',))
    masks={}
    for n in strata:
        path=folder/(n+'.bed');path.write_text(''.join(f'{chrom}\t{a}\t{b}\n' for a,b in all_masks[n]));masks[n]=path
    query=folder/'base.GT.vcf.gz';parent_hash=c.evaluation_view(parent,query)
    flips,counts=rank_calls(parent,receipt['model_sha256'],assay,capture,folder,budgets) if budgets else ({},{})
    methods={'v45':(parent_hash,query)};pairs={}
    for budget in budgets:
        label=str(budget);pairs[label]=len(flips[budget])//2
        if not flips[budget]:methods[label]=(parent_hash,query);continue
        dest=folder/(label+'.vcf.gz'); invariant=write_calls(parent,dest,flips[budget],assay,budget,'calibration')
        if invariant!=receipt['invariant_sha256']:raise ValueError('Changed genomic evidence')
        view=folder/(label+'.GT.vcf.gz');methods[label]=(c.evaluation_view(dest,view),view)
    unique={h:q for h,q in methods.values()};keys=[(h,mask) for h in unique for mask in masks]
    def execute(key):
        h,mask=key
        return score(args,unique[h],masks[mask],chrom,start,end,folder/(h[:12]+'-'+mask))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:results=dict(zip(keys,pool.map(execute,keys)))
    measured={m:{mask:results[h,mask] for mask in masks} for m,(h,_) in methods.items()}
    print(assay,chrom,start,{m:[round(x['f1'],5) for x in r.values()] for m,r in measured.items()},flush=True)
    return {'source_sha256':c.digest(raw),'pairs':pairs,'ranked':counts,'genomic':measured}


def main(args):
    sources=json.loads(args.sources.read_text());rows={};choice={}
    final=args.test_policy is not None
    if final:
        rule=json.loads(args.test_policy.read_bytes());choice=rule['budget_basis_points']
        chrom_windows=[('chr14',32_500_000,44_500_000),('chr16',77_500_000,87_500_000)]
    else:chrom_windows=[('chr14',22_000_000,32_000_000),('chr14',45_000_000,75_000_000)]
    with tempfile.TemporaryDirectory(dir=args.temp_dir) as tmp:
        for assay in ASSAYS:
            windows={};primary='outside' if assay=='hybrid' else 'all'
            for chrom,start,end in chrom_windows:
                key=f'{chrom}:{start}-{end}';directory=Path(tmp)/f'{assay}-{chrom}-{start}'
                budgets=([choice[assay]] if choice[assay] else []) if final else BUDGETS
                result=evaluate(args,Path(sources[assay][chrom]),assay,chrom,start,end,directory,budgets,final)
                windows[key]=result
            if not final:
                eligible=[];pooled={}
                for b in ['v45',*map(str,BUDGETS)]:
                    counts=[d['genomic'][b][primary] for d in windows.values()]
                    pooled[b]=count_metrics({k:sum(d[k] for d in counts) for k in ('query_tp','truth_tp','fp','fn')})
                    if b!='v45' and pooled[b]['f1']>pooled['v45']['f1'] and all(
                       w['genomic'][b][primary][metric]>=w['genomic']['v45'][primary][metric]
                       for w in windows.values() for metric in ('f1','recall')):
                        eligible.append(int(b))
                choice[assay]=max(eligible,key=lambda b:(pooled[str(b)]['f1'],pooled[str(b)]['recall'],-b)) if eligible else 0
                rows[assay]={'windows':windows,'pooled':pooled}
            else:rows[assay]={'windows':windows}
    if not final:
        policy={'schema':'vardepth-indel-swaps-v1','block_bp':BLOCK,'model46_sha256':c.digest(REPO/'filter/model46_sparse.json'),
                'budget_basis_points':choice,'training_capture_sha256':c.digest(args.capture)}
        with args.policy.open('x') as w:w.write(json.dumps(policy,indent=2)+'\n')
    report={'sample':'HG005','assays':rows,'policy_sha256':c.digest(args.test_policy if final else args.policy),
            'budgets':choice,'rtg_jar_sha256':c.digest(args.rtg_jar),'truth_sha256':c.digest(args.truth),'capture_sha256':c.digest(args.capture)}
    with args.report.open('x') as w:w.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(choice,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('sources','capture','truth','confident','sdf','rtg-jar','report'):p.add_argument('--'+name,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--policy',type=Path);g.add_argument('--test-policy',type=Path)
    p.add_argument('--java',default='java');p.add_argument('--jobs',type=int,default=2);p.add_argument('--temp-dir',type=Path);main(p.parse_args())
