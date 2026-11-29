"""Summarize changes in matched truth genotypes and short-indel size strata."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compact45 import call_class
from indel_errors45 import bin_indel, count_metrics, truth_key

BINS=('1-5','6-25','26-50')


def observe(path):
    by_size={b:Counter() for b in BINS}
    truth={'snp':{},'indel':{}}
    for name, field in [('fn','fn'),('tp-baseline','truth_tp'),('fp','fp'),('tp','query_tp')]:
        with pysam.VariantFile(path/(name+'.vcf.gz')) as records:
            for r in records:
                size=bin_indel(r)
                if size in BINS:
                    by_size[size][field]+=1
                    category='indel'
                elif call_class(r)=='SNP':
                    category='snp'
                else:
                    continue
                if field in ('fn','truth_tp'):
                    key=truth_key(r)
                    if key in truth[category]:
                        raise ValueError('Duplicate benchmark genotype in the same mask')
                    truth[category][key]=field
    def metrics(counter):
        return count_metrics({k:counter[k] for k in ('truth_tp','query_tp','fn','fp')})
    return truth,{k:metrics(b) for k,b in by_size.items()}


def allele_key(record):
    return record.chrom,record.start,record.ref,tuple(sorted(record.alleles[g] for g in record.samples[0]['GT']))


def fp_sources(study, cycle, directory):
    origins={}
    with pysam.VariantFile(study/'v50-wgs'/f'cycle{cycle}.vcf.gz') as calls:
        for r in calls:
            gt=r.samples[0].get('GT')
            if not gt or None in gt or not any(gt) or set(r.filter)-{'PASS','.'}:
                continue
            origins.setdefault(allele_key(r),set()).add(r.info.get('VD50') or 'retained_v48')
    counts={'indel':Counter(),'snp':Counter()}
    with pysam.VariantFile(directory/'fp.vcf.gz') as errors:
        for r in errors:
            category='indel' if bin_indel(r) in BINS else ('snp' if call_class(r)=='SNP' else None)
            if category:
                matches=origins.get(allele_key(r),set())
                counts[category][next(iter(matches)) if len(matches)==1 else 'unresolved']+=1
    return counts


def audit(root):
    result=json.loads((root/'RESULT.json').read_bytes())
    winner='c%02d'%result['cycle']
    st=root/'study/holdout'
    by_scope={}
    for scope in ('all','tandem'):
        truth={}
        totals={}
        for name in ('v48',winner,'deepvariant','gatk','strelka'):
            src=st/('errors/wgs-'+name if scope=='all' else 'tandem/'+name)/'all'
            truth[name],totals[name]=observe(src)
        contrasts={}
        for control in ('v48','deepvariant'):
            summary={}
            for t in ('snp','indel'):
                prev,now=truth[control][t],truth[winner][t]
                if prev.keys()!=now.keys():
                    raise ValueError('Truth genotypes differ between paired evaluations')
                changed={k:[] for k in ('recovered','newly_missed','missed_by_both')}
                for k in sorted(prev):
                    direction=('recovered' if prev[k]=='fn' and now[k]=='truth_tp' else
                               'newly_missed' if prev[k]=='truth_tp' and now[k]=='fn' else
                               'missed_by_both' if prev[k]==now[k]=='fn' else None)
                    if direction:
                        chrom,pos,alleles,gt=k
                        changed[direction].append({'chrom':chrom,'position_1based':pos+1,'alleles':alleles,'GT':gt})
                summary[t]={'counts':{k:len(v) for k,v in changed.items()},'truth_genotypes':changed}
            contrasts[control]=summary
        src = st/('errors/wgs-'+winner if scope=='all' else 'tandem/'+winner)/'all'
        by_scope[scope]={'short_indel_by_size':totals,'changes_vs':contrasts,
                         'false_positive_record_source':fp_sources(st,result['cycle'],src)}
    return {'coordinate_system':'GRCh38 1-based','candidate':winner,'strata':by_scope}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.results),indent=2)+'\n')
