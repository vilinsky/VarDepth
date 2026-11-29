"""Screen for duplicated individuals across panels and verify WGS and WES pairing from reads."""
import json
from pathlib import Path
import numpy as np
import pysam
from stage_public import HERE, OUT, PROTOCOL

def clean(r):
    return r.mapping_quality>=30 and not (r.flag & (4|256|512|1024|2048))

def genotype(bam,row):
    counts=bam.count_coverage('chr22',row.start,row.start+1,quality_threshold=25,read_callback=clean)
    data={b:int(v[0]) for b,v in zip('ACGT',counts)}
    a,b=data[row.ref],data[row.alts[0]]
    if a+b<10 or (a+b)/max(1,sum(data.values()))<0.95:return -1
    f=b/(a+b)
    return 0 if f<=.12 else 2 if f>=.88 else 1 if .25<=f<=.75 else -1

def main():
    people=list(PROTOCOL['external_donors']);panel_rows=[];wgs=[[] for s in people];wes=[[] for s in people];names=None
    for n in (1,2):
        with pysam.VariantFile(HERE/'panel'/str(n)/'panel.bcf') as panel:
            ids=list(panel.header.samples)
            if names is not None and names!=ids:raise ValueError('Panel order mismatch')
            names=ids;last=-1
            alignments=[[pysam.AlignmentFile(HERE/'study'/f'{s}-{n}'/'data'/(mode+'.bam')) for s in people] for mode in ('wgs','wes')]
            try:
                for row in panel.fetch('chr22'):
                    if row.start-last<3500 or len(row.ref)!=1 or len(row.alts)!=1 or len(row.alts[0])!=1 or any(x not in 'ACGT' for x in (row.ref,row.alts[0])):continue
                    rate=row.info['AF'][0]
                    if not .20<=rate<=.80:continue
                    last=row.start
                    panel_rows.append([sum(s['GT']) if None not in s['GT'] else -1 for s in row.samples.values()])
                    for store,handles in zip((wgs,wes),alignments):
                        for i,bam in enumerate(handles):store[i].append(genotype(bam,row))
            finally:
                for handles in alignments:
                    for bam in handles:bam.close()
    panel=np.array(panel_rows,dtype=np.int8).T; wg=np.array(wgs,dtype=np.int8);we=np.array(wes,dtype=np.int8)
    result={'chromosome':'chr22','candidate_SNPs':int(panel.shape[1]),'panel_samples':len(names),'allele_frequency':[.2,.8],'minimum_spacing_bp':3500,
            'read_filters':'MQ>=30, BQ>=25, depth>=10, diploid allele balances [0,.12], [.25,.75], [.88,1]; primary, QC-pass nonduplicate reads', 'donors':{}}
    for i,s in enumerate(people):
        valid=(panel>=0)&(wg[i]>=0);n=valid.sum(axis=1);diff=((panel!=wg[i])&valid).sum(axis=1)
        if n.min()<100:raise RuntimeError('Too few SNPs for panel duplicate check')
        idx=np.argmin(diff/n); matches={}
        for j,t in enumerate(people):
            good=(we[i]>=0)&(wg[j]>=0); k=int(good.sum());matches[t]=dict(sites=k,mismatches=int((we[i][good]!=wg[j][good]).sum()),concordance=float((we[i][good]==wg[j][good]).mean()) if k else None)
        result['donors'][s]=dict(closest_panel_id=names[idx],panel_shared_sites=int(n[idx]),panel_genotype_mismatches=int(diff[idx]),
               maximum_panel_concordance=round(float(1-diff[idx]/n[idx]),6),WES_against_WGS=matches)
    (OUT/'IDENTITY_CHECK.json').write_text(json.dumps(result,indent=2)+'\n')
    for s,d in result['donors'].items():print(s,d['maximum_panel_concordance'],d['WES_against_WGS'][s],flush=True)

if __name__=='__main__':main()
