"""Trace every original short-indel FP using physical fragments, GIAB masks and RTG split VCFs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import pysam
from study import BENCH, sha, save

sys.path[:0]=[str(BENCH),str(BENCH/'pilot50'),str(BENCH.parent/'caller')]
from errors50 import allele_key, observe
from indel_errors45 import BINS, bin_indel
from reconcile47 import pass_variant
from candidate_normalizer import normalize_biallelic
from context47 import reference_span, small_key
from repeat49 import Block, collect_observations


def key(row, seq):
    if not pass_variant(row):
        return None
    gt=row.samples[0]['GT']
    if any(not set(row.alleles[i])<=set('ACGT') for i in (0,*gt)):
        return None
    return tuple(sorted(normalize_biallelic(row.start,row.ref,row.alleles[i],seq) for i in gt if i))


def compact_text(k):
    return '|'.join(f'{pos+1}:{ref}>{alt}' for pos,ref,alt in k)


def load_records(path):
    with pysam.VariantFile(path) as stream:
        return list(stream)


def counter(path,seq):
    return Counter(k for row in load_records(path) if bin_indel(row) in BINS and (k:=key(row,seq)))


def annotated(directory,calls,seq):
    fp=counter(directory/'fp.vcf.gz',seq)
    tp=counter(directory/'tp.vcf.gz',seq)
    seen=Counter(k for r in load_records(calls) if (k:=key(r,seq)))
    return fp,tp,seen


def outcome(k, counts):
    fp,tp,seen=counts
    if fp[k]:
        return 'FP+TP' if tp[k] else 'FP'
    if tp[k]:
        return 'TP'
    return 'VCF_unscored' if seen[k] else 'genotype_replaced_or_removed'


def reads(bam,seq,chrom,ordered):
    spans=[]
    for pos,ref,alt in ordered:
        simple=small_key(pos,ref,alt,seq)
        spans.append(reference_span(simple,seq) if simple else (pos,pos+len(ref)))
    lo=min(a for a,b in spans); hi=max(b for a,b in spans)
    hap=[seq[lo:hi]]+[seq[lo:pos]+alt+seq[pos+len(ref):hi] for pos,ref,alt in ordered]
    full=[v for v in collect_observations(bam,chrom,seq,[Block(lo,hi,True)])[0] if v.direction=='full']
    counts=Counter(v.sequence for v in full)
    return lo,hi,[counts[v] for v in hap],sum(n for v,n in counts.items() if v not in hap)


def matches(src, seq, row, signature):
    loc=[p for p,r,a in signature]
    beg=max(0,min(row.start,*loc)-200);end=max(row.stop,*(p+len(r) for p,r,a in signature))+200
    vals=[]
    for q in src.fetch(row.chrom,beg,end):
        if key(q,seq)==signature:
            s=q.samples[0]
            vals.append(f"{q.pos}:{'/'.join(map(str,s['GT']))}:GQ={s.get('GQX') or s.get('GQ')}")
    return ','.join(vals) or '.'


def in_mask(mask,begin,end):
    return sum(max(0,min(b,end)-max(a,begin)) for a,b in mask if a<end and begin<b)


def compare_truth(old,new):
    before,_=observe(old);after,_=observe(new)
    changes={}
    for cl in before:
        if before[cl].keys()!=after[cl].keys():
            raise ValueError('Truth denominators do not agree')
        missed=[];recovered=[];shared=[]
        for record,old_status in before[cl].items():
            status=after[cl][record]
            chrom,pos,alleles,gt=record
            x=dict(chrom=chrom,pos1=pos+1,alleles=alleles,gt=gt)
            if status!=old_status:
                (missed if status=='fn' else recovered).append(x)
            elif status=='fn':
                shared.append(x)
        changes[cl]={'new_fn':missed,'recovered':recovered,'fn_both':shared}
    return changes


def russian_table(path,rows):
    lines=['# Все 44 исходных ложноположительных indel HG006',
           '',
           'Координаты указаны для chr22 в GRCh38, начиная с единицы. Первая позиция взята из VCF v50. '
           'В следующем столбце показаны координаты отдельных вызванных альтернатив после нормализации. '
           'Знак обозначает изменение длины в парах оснований. Полные последовательности REF и ALT, '
           'дозировка, попадание в маску и результат каждого из десяти циклов есть в [таблице TSV](FP44.tsv).',
           '',
           'Столбцы REF, ALT и «Прочие» считают физические фрагменты исходного BAM, '
           'перекрывающие оба фланга. Для двух ALT приведены отдельные числа в порядке исходных аллелей. '
           'Метки HC и Strelka показывают точное совпадение нормализованных альтернатив и дозировки '
           'с GATK HaplotypeCaller и Strelka2. Ноль при отсутствии пригодных фрагментов означает, что '
           'поддержку измерить не удалось.',
           '',
           '| № | Исходная позиция | Позиция и длина каждого ALT | REF | ALT | Прочие | Совпадение генотипа | Результат в v51 |',
           '|---:|---:|---|---:|---|---:|---|---|']
    special={42119331:'Одна запись после устранения дубля, RTG TP',
             42148447:'Дополнительная вставка +8 снята, в блоке сохранена +10',
             42507628:'Гетерозиготная вставка +2 снята',
             43448578:'Две записи заменены одним генотипом с делециями 16 и 12 п. н.'}
    for r in rows:
        pos=r['raw_pos1']; status=r['final']
        text=special.get(pos) or {'VCF_unscored':'Сохранён вне уверенной области GIAB',
                                 'FP':'Сохраняется FP, сложный генотип с двумя ALT'}.get(status,status)
        edits=[]
        for value in r['normalized_called_alleles'].split('|'):
            site,allele=value.split(':');ref,alt=allele.split('>')
            edits.append(f'{site} ({len(alt)-len(ref):+})')
        support=', '.join(name for field,name in [('gatk_same_genotype','HC'),('strelka_same_genotype','Strelka')]
                          if r[field]!='.') or '—'
        altcounts=r['alt_fragments'].replace('|',' / ')
        lines.append(f"| {r['case']} | {pos} | {', '.join(edits)} | {r['ref_fragments']} | "
                     f"{altcounts} | {r['other_fragments']} | {support} | {text} |")
    path.write_text('\n'.join(lines)+'\n')


def main(a):
    h=a.archive/'measured30/study/holdout'
    meta=json.loads((h/'data/INPUTS.json').read_bytes())
    expected=meta['data_sha256']
    hashes={n:sha(path) for n,path in [('wgs.bam',a.bam),('chr22.fa',a.fa)]}
    if any(hashes[n]!=expected[n] for n in hashes):
        raise ValueError('Audit must use the original reference and measured-30x read templates')
    with pysam.FastaFile(a.fa) as ref:
        seq=ref.fetch('chr22')
    full=a.archive/'study/holdout'
    mask=[(int(p[1]),int(p[2])) for line in (full/'data/confident.bed').read_text().splitlines()
          if (p:=line.split()) and p[0]=='chr22']
    base=h/'v50-wgs/cycle3.vcf.gz';old=h/'errors/wgs-c03/all'
    orig=load_records(old/'fp.vcf.gz')
    orig=[v for v in orig if bin_indel(v) in BINS]
    if len(orig)!=44 or len({key(r,seq) for r in orig})!=44:
        raise ValueError('Expected exactly 44 independently traceable original FP')
    raw_calls={allele_key(r):r for r in load_records(base) if pass_variant(r)}
    result=a.out
    fixed=json.loads((result/'FREEZE.json').read_bytes())['cycle']
    stats={}
    for k in range(1,11):
        name=f'c{k:02}'
        stats[k]=annotated(result/'errors/HG006'/name/'all',result/'calls/HG006'/name/'calls.vcf.gz',seq)
    counts=Counter();stages=Counter();rows=[];pair_support=Counter()
    with (pysam.AlignmentFile(a.bam) as bam, pysam.VariantFile(h/'assembly/gatk/calls.vcf.gz') as gatk,
          pysam.VariantFile(h/'assembly/strelka/calls.vcf.gz') as strelka):
        for i,v in enumerate(orig,1):
            raw=raw_calls[allele_key(v)];s=raw.samples[0]
            genotype=key(v,seq)
            altids=sorted(set(s['GT'])-{0})
            edits=[normalize_biallelic(raw.start,raw.ref,raw.alleles[g],seq) for g in altids]
            lo,hi,n,other=reads(bam,seq,v.chrom,edits)
            support=[matches(source,seq,raw,genotype) for source in (gatk,strelka)]
            pair_support[tuple(vv!='.' for vv in support)]+=1
            statuses=[outcome(genotype,stats[k]) for k in range(1,11)]
            resolved=next((j+1 for j,vv in enumerate(statuses) if 'FP' not in vv),None)
            final=statuses[fixed-1];counts[final]+=1;stages[str(resolved)]+=1
            corrected=[in_mask(mask,p,p+len(r)) for p,r,alt in edits]
            assessed=[in_mask(mask,p,p+1) for p,r,alt in edits]
            note={'FP':'RTG still reports this normalized genotype as FP',
                  'FP+TP':'RTG reports one FP and another matching genotype as TP',
                  'TP':'A query genotype with the same canonical edits/dosage is RTG TP',
                  'genotype_replaced_or_removed':'Final calls contain no equal canonical allele/dosage tuple',
                  'VCF_unscored':'Genotype remains in final VCF and is absent from final RTG TP and FP'}[final]
            rows.append(dict(case=i,chrom=v.chrom,raw_pos1=raw.pos,raw_ref=raw.ref,
                             called_alt='|'.join(raw.alleles[g] for g in altids),
                             raw_gt=('|' if s.phased else '/').join(map(str,s['GT'])),native_source=raw.info.get('SOURCE') or '.',
                             raw_DP=s.get('DP'),raw_GQ=s.get('GQ'),raw_ref_len=len(raw.ref),
                             normalized_called_alleles=compact_text(edits),canonical_dosage=compact_text(genotype),
                             size_bin=bin_indel(v),raw_confident_ref_bases=in_mask(mask,v.start,v.stop),
                             canonical_confident_ref_bases='|'.join(map(str,corrected)),canonical_anchor_inside='|'.join(map(str,assessed)),
                             gatk_same_genotype=support[0],strelka_same_genotype=support[1],
                             fragment_span_1based=f'{lo+1}-{hi}',ref_fragments=n[0],
                             alt_fragments='|'.join(map(str,n[1:])),other_fragments=other,
                             total_full_fragments=sum(n)+other,first_cycle_without_fp=resolved or '.',
                             **{f'c{k+1:02}':v for k,v in enumerate(statuses)},final=final,interpretation=note))
    with (result/'FP44.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    russian_table(result/'FP44_RU.md',rows)
    beforefp=counter(old/'fp.vcf.gz',seq); nowfp=stats[fixed][0]
    extra=nowfp-beforefp
    summary={'original':len(orig),'final_short_fp':sum(nowfp.values()),'final_of_old':dict(counts),
             'first_cycle_without_fp':dict(stages),'canonical_new_fp':{compact_text(k):n for k,n in extra.items()},
             'every_final_fp':{compact_text(k):n for k,n in nowfp.items()},
             'canonical_support_HC_ST':{str(key):v for key,v in pair_support.items()},'audit_input_sha256':hashes,
             'source_raw_reference_longer_than_20':sum(r['raw_ref_len']>20 for r in rows),
             'unscored_final_with_zero_canonical_confident_ref_overlap':sum(r['final']=='VCF_unscored' and
                   all(int(v)==0 for v in r['canonical_confident_ref_bases'].split('|')) for r in rows),
             'truth_transitions':{}}
    for label in ('HG006','HG001','HG003','HG004','HG006nom'):
        start=old if label=='HG006' else result/'errors'/label/'v50/all'
        summary['truth_transitions'][label]=compare_truth(start,result/'errors'/label/f'c{fixed:02}'/'all')
    save(result/'FP_AUDIT.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('archive','out','fa','bam'):
        p.add_argument('--'+opt,type=Path,required=True)
    main(p.parse_args())
