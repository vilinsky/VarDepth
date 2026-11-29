"""Prepare measured-depth assays separately from the immutable HPRC evaluation inputs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from stage_public import HERE, OUT, PROJECT, PROTOCOL, REF, REF_MD5

bench=PROJECT/'work/vardepth-v45/benchmark'
sys.path[:0]=[str(bench/'pilot47'),str(bench/'pilot48')]
from prepare47 import bed_records, inverse, write_bed
from prepare_hg003 import depth

def link(src,dst):
    if not dst.exists(): os.link(src,dst)

def sha(path):
    with path.open('rb') as fh: return hashlib.file_digest(fh,'sha256').hexdigest()

def one(job):
    sample, n=job; core=PROTOCOL['windows_chr22_bed0'][n-1]; context=[core[0]-1000000,core[1]+1000000]
    d=HERE/'study'/f'{sample}-{n}'/'data';d.mkdir(parents=True,exist_ok=True)
    evaluation=HERE/'evaluation'/f'{sample}-{n}'/'data';evaluation.mkdir(parents=True,exist_ok=True)
    orig=HERE/'public'/sample
    if (d/'INPUTS.json').is_file() and (evaluation/'INPUTS.json').is_file(): return
    for name in ('chr22.fa','chr22.fa.fai','chr22.dict','chr22.b38.gmap.gz'):
        link(REF.parent/name,d/name)
    for assay in ('wgs','wes'):
        for ext in ('bam','bam.bai'):
            link(orig/f'{assay}.{n}.{ext}',d/f'{assay}.{ext}')
    observed,_=depth(d/'wgs.bam',core)
    if observed<8:raise ValueError(f'Unexpected WGS depth {sample} window {n}: {observed}')
    fraction=round(min(1.,1./observed),6)
    with (d.parent/'prepare.log').open('a') as log:
        if not (d/'lowpass.bam.bai').is_file():
            subprocess.run(['samtools','view','--no-PG','--subsample-seed','5101','--subsample',str(fraction),'-b','-o',d/'lowpass.bam',d/'wgs.bam'],check=True,stderr=log)
            subprocess.run(['samtools','index',d/'lowpass.bam'],check=True,stderr=log)
        if not (d/'hybrid.bam.bai').is_file():
            subprocess.run(['samtools','merge','-f','--no-PG','-o',d/'hybrid.bam',d/'lowpass.bam',d/'wes.bam'],check=True,stderr=log)
            subprocess.run(['samtools','index',d/'hybrid.bam'],check=True,stderr=log)
    _,spans=depth(d/'wes.bam',context,with_mask=True)
    if not spans:raise ValueError('WES coverage mask empty')
    write_bed(d/'capture.bed',spans);write_bed(d/'test.bed',[core])
    model_out=inverse(bed_records(d/'capture.bed',*core,padding=100),*core);write_bed(d/'outside.bed',model_out)
    actual={m:depth(d/(m+'.bam'),core)[0] for m in ('lowpass','wes','hybrid')};actual['wgs']=observed
    record=dict(sample=sample,chrom='chr22',holdout_bed0=core,input_bed0=context,reference_md5=REF_MD5,mean_mq20_bq20_depth=actual,
                seed=5101,lowpass_fraction=fraction,actual_mix=True,caller_target='empirical WES depth >=10 after MQ20/BQ20',
                assay_sha256={m:sha(d/(m+'.bam')) for m in actual})
    (d/'INPUTS.json').write_text(json.dumps(record,indent=2)+'\n')
    targets=HERE/'consensus.lifted.bed'
    write_bed(evaluation/'capture.bed',bed_records(targets,*context));write_bed(evaluation/'outside.bed',inverse(bed_records(targets,*core,padding=100),*core))
    write_bed(evaluation/'confident.bed',bed_records(orig/'truth.source.bed',*context))
    for name in ('chr22.fa','chr22.fa.fai','test.bed'):link(d/name,evaluation/name)
    for ext in ('vcf.gz','vcf.gz.tbi'):link(orig/f'truth.{n}.{ext}',evaluation/f'unsorted-truth.{ext}')
    link(d/'INPUTS.json',evaluation/'INPUTS.json')
    print(sample,n,{k:round(v,3) for k,v in actual.items()},flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one,[(s,n) for n in (1,2) for s in PROTOCOL['external_donors']]))
