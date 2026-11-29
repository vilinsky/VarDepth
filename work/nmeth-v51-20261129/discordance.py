"""Pair truth-side off-target SNP genotypes and count changed calls by independently measured panel frequency."""
from collections import Counter
from pathlib import Path
import subprocess
import pysam
from summarize import HERE,OUT,PEOPLE,tsv

def snps(path):
    found=set()
    with pysam.VariantFile(path) as src:
        for rec in src:
            gt=rec.samples[0]['GT']
            if None in gt or len(gt)!=2:continue
            alleles=tuple(sorted(rec.alleles[k] for k in gt))
            if rec.ref not in {'A','C','G','T'} or any(a not in {'A','C','G','T'} for a in alleles):continue
            key=(rec.pos,rec.ref,alleles)
            if key in found:raise ValueError(('duplicate truth genotype',path,key))
            found.add(key)
    return found

def main():
    output=[];overall=Counter()
    for n in (1,2):
        panel={}
        cmd=['bcftools','query','-f','%POS\t%REF\t%ALT\t%AF\n',HERE/'panel'/str(n)/'panel.bcf']
        for line in subprocess.check_output(cmd,text=True).splitlines():
            pos,ref,alt,freq=line.split();panel[int(pos),ref,alt]=float(freq)
        for sample in PEOPLE:
            base=HERE/'evaluation'/f'{sample}-{n}'/'rtg/hybrid'
            by_method=[]
            for m in ('VarDepth-v51','DeepVariant-WES-plus-GLIMPSE2'):
                p=base/m/'outside';true=snps(p/'tp-baseline.vcf.gz');miss=snps(p/'fn.vcf.gz')
                if true&miss:raise ValueError('Ambiguous truth status')
                by_method.append((true,miss))
            (va,mv),(routed,mr)=by_method
            if va|mv!=routed|mr:raise ValueError('Disparate truth denominators')
            counts=Counter()
            for pos,ref,gt in va|mv:
                k=pos,ref,gt;alts=set(gt)-{ref};af=[panel.get((pos,ref,a)) for a in alts]
                if len(alts)!=1:group='multiallelic genotype'
                elif af[0] is None:group='absent from reference'
                else:
                    maf=min(af[0],1-af[0])
                    group='MAF <1%' if maf<.01 else ('MAF 1–<5%' if maf<.05 else 'MAF ≥5%')
                label='both' if k in va and k in routed else 'VarDepth only' if k in va else 'split workflow only' if k in routed else 'neither'
                counts[group,label]+=1
            for (group,label),num in sorted(counts.items()):
                output.append(dict(sample=sample,window=n,panel_stratum=group,truth_SNP_recovered_by=label,count=num))
            overall.update(counts)
    tsv(OUT/'source-data/off-target-truth-SNPs.tsv',output)
    for group in sorted({g for g,_ in overall}):
        print(group,dict((label,overall[group,label]) for label in ('both','VarDepth only','split workflow only','neither')))

if __name__=='__main__':main()
