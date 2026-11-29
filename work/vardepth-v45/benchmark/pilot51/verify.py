"""Check saved evidence and compute matched-block F1 intervals on symmetrically normalized calls."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pysam
from study import BENCH, CALLER, LABELS, metrics, sha, save

sys.path[:0]=[str(BENCH),str(BENCH/'pilot48')]
from compact45 import call_class
from indel_errors45 import BINS,bin_indel
from paired48 import BLOCK,PARTS,paired


def block_counts(out,label,tool,kind):
    report=out/'symmetric'/label/(tool+'.json')
    j=json.loads(report.read_bytes())
    chrom,lo,hi=j['region_bed0']
    values=np.zeros(((hi-lo+BLOCK-1)//BLOCK,4),dtype=int)
    root=out/'symmetric-errors'/label/tool/'all'
    for col,(metric,part) in enumerate(PARTS):
        with pysam.VariantFile(root/(part+'.vcf.gz')) as f:
            for row in f:
                included=(call_class(row)=='SNP') if kind=='SNP' else (bin_indel(row) in BINS)
                if included:
                    if row.chrom!=chrom or not lo<=row.start<hi:
                        raise ValueError('Split record outside window')
                    values[(row.start-lo)//BLOCK,col]+=1
    ind,snp=metrics(report)
    expect=snp if kind=='SNP' else ind
    if list(values.sum(axis=0))!=[expect[k] for k,p in PARTS]:
        raise ValueError('Block counts disagree with vcfeval')
    return values


def check(a):
    out=a.out
    read=lambda p:json.loads(p.read_bytes())
    freeze=read(out/'FREEZE.json')
    winner='c%02d'%freeze['cycle']
    if freeze['caller_sha256']!=sha(CALLER) or freeze['protocol_sha256']!=sha(BENCH/'pilot51/protocol.json'):
        raise ValueError('Frozen caller or selection rule changed')
    for file,digest in freeze['score_sha256'].items():
        if sha(out/'scores/HG006'/file)!=digest:
            raise ValueError('A development score changed after selection')
    lock=read(CALLER.parent/'RELEASE_LOCK.json')['files']
    if not all(sha(CALLER.parent/path)==val for path,val in lock.items()):
        raise ValueError('Release lock mismatch')
    stats={}
    assembly_hashes={}
    for label,window in LABELS.items():
        root=a.archive/('measured30/study/holdout' if label=='HG006' else 'study/'+window)
        meta=read(root/'data/INPUTS.json')
        assembly_hashes[label]={}
        for source in ('gatk','strelka'):
            folder=root/'assembly'/source
            assembly=read(folder/'COMPLETE.json')
            for file in ('calls.vcf.gz','reference.g.vcf.gz'):
                if sha(folder/file)!=assembly['outputs'][file]:
                    raise ValueError('Assembly input hash mismatch')
            if meta['data_sha256']['wgs.bam']!=assembly['wgs_sha256'] or meta['sample']!=assembly['sample']:
                raise ValueError('Assembly identity mismatch')
            assembly_hashes[label][source]=assembly['outputs']
        receipt=read(out/'calls'/label/winner/'RUN.json')
        target=out/'calls'/label/winner/'calls.vcf.gz'
        if sha(target)!=receipt['output_sha256'] or sha(root/'v50-wgs/cycle3.vcf.gz')!=receipt['base_sha256']:
            raise ValueError('Call hash mismatch for '+label)
        with pysam.VariantFile(target) as f:
            if list(f.header.samples)!=[meta['sample']] or not any(f.fetch('chr22')):
                raise ValueError('Final VCF/index mismatch')
        baseline=read(out/'scores'/label/'v50.json')
        measured=read(out/'scores'/label/(winner+'.json'))
        if not all(baseline[k]==measured[k] for k in ('sample','mask','region_bed0','truth_sha256','engine_sha256','reference_sha256')):
            raise ValueError('Assessment inputs differ')
        if metrics(out/'scores'/label/(winner+'.json'))!=metrics(out/'symmetric'/label/'v51.json'):
            raise ValueError('Frozen VCF changed metrics under independent normalization')
        methods=['v50','DeepVariant','GATK'] if label=='HG006' else ['v50']
        stats[label]={}
        for cl in ('indel','SNP'):
            candidate=block_counts(out,label,'v51',cl)
            stats[label][cl]={m:paired(candidate,block_counts(out,label,m,cl)) for m in methods}
    audit=read(out/'FP_AUDIT.json')
    with (out/'FP44.tsv').open() as stream:
        table=list(csv.DictReader(stream,delimiter='\t'))
    indel,_=metrics(out/'scores/HG006'/(winner+'.json'))
    if (len(table)!=44 or len({r['raw_pos1'] for r in table})!=44 or sum(audit['final_of_old'].values())!=44
            or audit['final_short_fp']!=indel['fp'] or indel['truth_count']!=618):
        raise ValueError('Original error accounting mismatch')
    protected=read(out/'PROTECTED.json')
    for mode,rec in protected.items():
        vcf=out/'protected'/mode/'calls.vcf.gz'
        if sha(vcf)!=rec['vcf_sha256'] or sha(Path(str(vcf)+'.tbi'))!=rec['index_sha256']:
            raise ValueError('Protected VCF integrity failure')
        baseline=a.archive/'study/holdout'/('v50-'+mode)/'cycle3.vcf.gz'
        if sha(baseline)!=rec['vcf_sha256'] or sha(Path(str(baseline)+'.tbi'))!=rec['index_sha256']:
            raise ValueError('Protected assay differs from frozen v50')
    save(out/'PAIRED.json',{'block_bases':BLOCK,'draws':12000,'seed':4802,'normalization':'independent bcftools on truth and all queries',
                            'scope':'Within-window spatial resampling; HG006 is the v51 development window','results':stats})
    save(out/'VERIFY.json',{'historical_release_files':len(lock),'paired_inputs_verified':list(LABELS),
                            'development_cycles':len(freeze['score_sha256']),'frozen_cycle':freeze['cycle'],
                            'original_cases_verified':len(table),'protected_assays':list(protected),
                            'caller_sha256':sha(CALLER),'assembly_input_sha256':assembly_hashes,
                            'reference_sha256':read(out/'scores/HG006/v50.json')['reference_sha256'],
                            'raw_BAM_sha256':audit['audit_input_sha256']['wgs.bam']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    check(p.parse_args())
