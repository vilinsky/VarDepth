"""Aggregate paired truth- and query-side counts, retaining the donor as the unit of comparison."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'outputs/nmeth-v51-20261129'
PEOPLE=list(json.loads((OUT/'PROTOCOL.json').read_text())['external_donors'])
COUNTS=('truth_tp','query_tp','fp','fn')
def add(rows):
    t,q,fp,fn=(sum(x[c] for x in rows) for c in COUNTS)
    p=q/(q+fp) if q+fp else None;r=t/(t+fn) if t+fn else None
    f=2*p*r/(p+r) if p and r else (0. if t+fn or q+fp else None)
    return dict(truth_tp=t,query_tp=q,fp=fp,fn=fn,precision=p,recall=r,f1=f)
def tsv(path, rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def build():
    raw=[]
    for case in sorted((OUT/'external').iterdir()):
        sample,num=case.name.rsplit('-',1)
        for f in sorted(case.glob('*/*.json')):
            doc=json.loads(f.read_text())
            if 'metrics' not in doc:continue
            for region,res in doc['metrics'].items():
                for variant,counts in [('SNP',res['classes']['SNP']),('indel',res['short_indels_1_50'])]:
                    if counts is None:continue
                    raw.append(dict(cohort='technical' if sample=='HG002' else 'external',sample=sample,window=int(num),assay=doc['assay'],region=region,
                                method=f.stem,variant=variant,confident_bp=doc['mask'][region]['bases'],**{c:counts[c] for c in (*COUNTS,'precision','recall','f1')}))
    folder=OUT/'source-data';folder.mkdir(exist_ok=True);tsv(folder/'regional-counts.tsv',raw)
    donors=defaultdict(list);groups=defaultdict(list)
    for r in raw:
        ds=tuple(r[k] for k in ('cohort','sample','assay','region','method','variant'));donors[ds].append(r)
        gs=(ds[0],*ds[2:]);groups[gs].append(r)
    by_person=[]
    for k,rows in sorted(donors.items()):
        by_person.append(dict(zip(('cohort','sample','assay','region','method','variant'),k),window_count=len(rows),confident_bp=sum(r['confident_bp'] for r in rows),**add(rows)))
    by_group=[]
    for k,rows in sorted(groups.items()):
        by_group.append(dict(zip(('cohort','assay','region','method','variant'),k),donors=len({s['sample'] for s in rows}),window_count=len(rows),
                             confident_bp=sum(r['confident_bp'] for r in rows),**add(rows)))
    tsv(folder/'per-donor.tsv',by_person);tsv(folder/'pooled.tsv',by_group)
    pairs=defaultdict(dict)
    for r in by_person:
        if r['cohort']=='external' and r['region']=='outside' and r['assay']=='hybrid' and r['variant']=='SNP' and r['window_count']==2:
            pairs[r['sample']][r['method']]=r
    methods=['VarDepth-v51','DeepVariant-WES-plus-GLIMPSE2'];px=[]
    for s in PEOPLE:
        if all(m in pairs[s] for m in methods):
            a,b=[pairs[s][m] for m in methods];px.append(dict(sample=s,**{m:pairs[s][m]['f1'] for m in methods},delta_percentage_points=100*(a['f1']-b['f1']),
              delta_fp=a['fp']-b['fp'],delta_fn=a['fn']-b['fn']))
    tsv(folder/'paired-primary.tsv',px)
    detail={'paired':px}
    if len(px)==4:
        d=[r['delta_percentage_points'] for r in px]; nonzero=[v for v in d if v!=0];k=sum(v>0 for v in nonzero);n=len(nonzero)
        detail.update(mean_paired_difference_pp=mean(d),range_pp=[min(d),max(d)],positive=k,independent_donors=n,
                      exact_two_sided_sign_test=min(1.,2*sum(math.comb(n,j) for j in range(min(k,n-k)+1))/2**n),
                      inference='Descriptive donor effects conditional on these two intervals, common panel and sample preparation.')
    (OUT/'PRIMARY.json').write_text(json.dumps(detail,indent=2)+'\n')
    return by_group,px
if __name__=='__main__':
    group,paired=build()
    for r in group:
        if r['cohort']=='external' and ((r['assay']=='hybrid' and (r['region'],r['variant']) in (('outside','SNP'),('capture','indel'))) or (r['assay'] in ('lowpass','wgs') and r['region']=='all')):
            print(r['assay'],r['region'],r['variant'],r['method'],r['window_count'],round((r['f1'] or 0)*100,3),r['fp'],r['fn'])
