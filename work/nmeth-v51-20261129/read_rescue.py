"""Exploratory comparator: append nonoverlapping off-panel PASS SNP calls from DeepVariant on the same merged BAM."""
from bisect import bisect_right, bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pysam
from score_external import HERE,OUT,PROTOCOL,score

METHOD='Split-plus-off-panel-DeepVariant'
PLAN='Starting from the prespecified DeepVariant-WES plus GLIMPSE2 split, outside the fixed target append each biallelic PASS SNP from DeepVariant WGS-preset on the merged reads if its alternate allele is absent from the exact normalized panel and its position does not overlap an existing split call. Use the same unphased genotype, no learned or fit thresholds. Compare the original four donors on chr22 under identical normalization and scoring. This exploratory rule was specified after inspecting primary results and allele-frequency attribution; it is not the prespecified primary comparator.'
def one(case):
    sample,n=case.rsplit('-',1)
    d=HERE/'evaluation'/case
    folder=d/'normalized/hybrid'
    combined=folder/'DeepVariant-WES-plus-GLIMPSE2.vcf.gz'
    dv=folder/'DeepVariant-WGS.vcf.gz'
    output=d/(METHOD+'.vcf.gz')
    target=[(int(a),int(b)) for c,a,b in map(str.split,(d/'data/capture.bed').read_text().splitlines()) if c=='chr22']
    starts=[x for x,y in target]
    panel=HERE/'panel'/n/'panel.bcf'
    if not output.is_file():
        with pysam.VariantFile(panel) as inp:
            catalog={(v.start,v.ref,v.alts[0]) for v in inp if v.alts and len(v.ref)==len(v.alts[0])==1}
        with pysam.VariantFile(combined) as baseline, pysam.VariantFile(dv) as reads:
            header=baseline.header.copy()
            original=list(baseline);blocks=[]
            for r in original:
                if blocks and r.start<=blocks[-1][1]:blocks[-1]=(blocks[-1][0],max(r.stop,blocks[-1][1]))
                else:blocks.append((r.start,r.stop))
            occupied=[a for a,b in blocks];inserts=[]
            for r in reads:
                if set(r.filter)-{'PASS','.'} or not r.alts or len(r.alts)!=1 or len(r.ref)!=1 or len(r.alts[0])!=1:continue
                if (r.start,r.ref,r.alts[0]) in catalog:continue
                i=bisect_right(starts,r.start)-1;j=bisect_right(occupied,r.start)-1
                if (i>=0 and r.start<target[i][1]) or (j>=0 and r.start<blocks[j][1]):continue
                gt=r.samples[sample].get('GT')
                if not gt or len(gt)!=2 or None in gt or not any(gt):continue
                out=header.new_record(contig=r.chrom,start=r.start,alleles=r.alleles);out.filter.add('PASS')
                out.samples[sample]['GT']=tuple(sorted(gt));inserts.append(out)
            pos=[r.start for r in inserts]
            if len(pos)!=len(set(pos)):raise ValueError(f'Conflicting DeepVariant SNPs at same position: {case}')
            with pysam.VariantFile(output,'wz',header=header) as writer:
                for r in sorted(original+inserts,key=lambda r:(r.start,r.ref,r.alts)):writer.write(r)
        pysam.tabix_index(str(output),preset='vcf',force=True)
        (d/(METHOD+'.json')).write_text(json.dumps(dict(added_snps=len(inserts),case=case))+'\n')
    score('hybrid',case,[(METHOD,output)])
    print(case,flush=True)

if __name__=='__main__':
    plan=OUT/'EXPLORATORY_SPLIT_CONTROL.json'
    if not plan.exists():plan.write_text(json.dumps(dict(fixed_utc=datetime.now(timezone.utc).isoformat(),plan=PLAN),indent=2)+'\n')
    os.environ['PATH']='/usr/local/opt/openjdk@17/bin:'+os.environ['PATH']
    with ThreadPoolExecutor(3) as pool:list(pool.map(one,[f'{s}-{n}' for n in (1,2) for s in PROTOCOL['external_donors']]))
