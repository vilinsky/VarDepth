"""Stratify matched FP/FN by fragment evidence, reference context and panel presence."""
import argparse
from bisect import bisect_left,bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

import pysam

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'caller'))
from reconcile47 import digest, gather, local_context, record_genotype, simple_record, small_key
from context47 import count_fragments, reference_and_bam


def errors(path,reference):
    rows=[]
    with pysam.VariantFile(path) as data:
        for record in data:
            gt=record_genotype(record.samples[0])
            if None in gt or not any(gt):continue
            ref=record.ref
            called=[record.alleles[i] for i in set(gt)-{0}]
            if any(0<abs(len(ref)-len(a))<=50 for a in called):
                typ='indel'
            elif len(ref)==1 and all(len(a)==1 for a in called):
                typ='snp'
            else:typ='other'
            match=simple_record(record,reference)
            rows.append((typ,record.start,match))
    return rows


def panel_truth(path,chrom,begin,end,reference):
    alleles=set()
    with pysam.VariantFile(path) as data:
        for record in data.fetch(chrom,max(0,begin-512),min(len(reference),end+512)):
            for alt in record.alts or ():
                key=small_key(record.start,record.ref,alt,reference)
                if key is not None:alleles.add(key)
    return alleles


def audit(path,errors_dir,bam_path,reference_path,panel,native,sources):
    info=json.loads(path.read_bytes());sample=info['sample'];chrom,begin,end=info['region_bed0']
    with pysam.AlignmentFile(bam_path,reference_filename=reference_path) as bam:
        reference=reference_and_bam(reference_path,bam,chrom)
        group={k:errors(errors_dir/(k+'.vcf.gz'),reference) for k in ('fp','fn')}
        keys={row[2][0] for records in group.values() for row in records if row[2]}
        support=count_fragments(bam,reference,chrom,begin,end,keys)
    panel_alleles=panel_truth(panel,chrom,begin,end,reference)
    native_rows=gather(native,sample,reference,chrom,begin,end)
    donors={k:gather(v,sample,reference,chrom,begin,end) for k,v in sources.items()}
    positions=sorted({k[0] for k in panel_alleles})
    answer={}
    for error, records in group.items():
        answer[error]={}
        for typ in ('snp','indel','other'):
            counts=Counter();local=[]
            for kind,pos,matched in records:
                if typ!=kind:continue
                counts['total']+=1
                if not matched:
                    counts['complex_or_unresolved_representation']+=1
                    continue
                key,dose=matched
                refs,alts,back,mq,bq,tail,starts,ambiguous=support[key]
                same=key in panel_alleles
                h1,h2,entropy,span,gc=local_context(reference,key)
                near=bisect_right(positions,pos+5)-bisect_left(positions,pos-5)-int(pos in (key[0],) and same)
                truths={name:bool(key in table and table[key].dosage==dose) for name,table in donors.items()}
                state='not_in_native_catalog' if key not in native_rows else 'native_exact_genotype' if native_rows[key].dosage==dose else 'native_other_genotype'
                counts[state]+=1
                counts['in_panel']+=int(same)
                counts['no_informative_fragment']+=int(refs+alts==0)
                counts['unsupported_alt']+=int(alts==0)
                counts['single_alt_fragment']+=int(alts==1)
                counts['multiple_alt_fragments']+=int(alts>1)
                counts['repeat_homopolymer_ge6']+=int(h1>=6)
                counts['repeat_dinucleotide_ge8']+=int(h2>=8)
                counts['panel_neighbors_5bp']+=int(near>0)
                counts['distinct_strands_support']+=int(0<back<alts)
                for name,match in truths.items():counts[name+'_same_gt']+=int(match)
                local.append({'pos1':key[0]+1,'indel_length':abs(len(key[1])-len(key[2])),
                              'dosage':dose,'nearby_panel_alleles_5bp':near,'panel_contains_allele':same,
                              'fragments_ref':refs,'fragments_alt':alts,'ambiguous_fragments':ambiguous,
                              'alt_both_strands':0<back<alts,'alt_mq_mean':mq,
                              'repeat_run1':h1,'repeat_run2':h2,'equivalent_span':span,'native':state,
                              'same_genotype_in_evidence':truths})
            local.sort(key=lambda r:(-r['fragments_alt'],-r['repeat_run1'],-r['nearby_panel_alleles_5bp'],r['pos1']))
            answer[error][typ]={'counts':dict(counts),'top_examples':local[:4]}
    return {'comparison_sha256':digest(path),'sample':sample,'assay':info['assay'],
            'region_bed0':info['region_bed0'],'bam_sha256':digest(bam_path),'panel_sha256':digest(panel),
            'sources':{name:digest(p) for name,p in sources.items()},'strata':answer,
            'unit':'RTG split query FP or truth FN genotype; matched CIGAR variants normalized; overlaps/compound genotypes retained as separate category'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('comparison','errors','bam','reference','panel','native','out'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--evidence',action='append',default=[])
    a=parser.parse_args()
    sources={k:Path(v) for k,v in (x.split('=',1) for x in a.evidence)}
    got=audit(a.comparison,a.errors,a.bam,a.reference,a.panel,a.native,sources)
    with a.out.open('x') as f:f.write(json.dumps(got,indent=2)+'\n')
