"""Retrieve only the registered public read intervals, record sample identity and separate truth."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pysam

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
OUT=PROJECT/'outputs/nmeth-v51-20261129'
PROTOCOL=json.loads((OUT/'PROTOCOL.json').read_bytes())
REF=PROJECT/'work/neural-data/reference/chr22.fa'
REF_MD5='ac37ec46683600f808cdd41eac1d55cd'

def get(url,destination):
    if destination.is_file():
        return
    tmp=destination.with_name(destination.name+'.download')
    subprocess.run(['curl','-fLsS','--connect-timeout','15','--max-time','230','--retry','2','-o',tmp,url],check=True)
    tmp.replace(destination)

def sources():
    people={s:{} for s in PROTOCOL['external_donors']}
    for line in (HERE/'nygc.index').read_text().splitlines():
        if line.startswith('#'): continue
        fields=line.split('\t')
        if fields[9] in people:
            sample=fields[9]; path=f'https://s3.amazonaws.com/1000genomes/1000G_2504_high_coverage/data/{fields[2]}/{sample}.final.cram'
            people[sample]['wgs']=[path,path+'.crai']
    for line in (HERE/'exome.index').read_text().splitlines():
        if line.startswith('#'): continue
        fields=line.split('\t'); path=fields[0].replace('ftp:/','https://',1)
        sample=path.split('/')[-3]
        if sample in people:
            people[sample]['wes']=[path,fields[2].replace('ftp:/','https://',1)]
    for row in csv.DictReader((HERE/'hprc-callsets.csv').open()):
        if row['sample_id'] in people and row['reference']=='GRCh38_no_alt' and row['caller']=='dipcall' and row['file_type'] in ('VCF','TBI','BED'):
            people[row['sample_id']][row['file_type']]=row['s3_path'].replace('s3://human-pangenomics/','https://human-pangenomics.s3.us-west-2.amazonaws.com/',1)
    if any(set(p)!={'wgs','wes','VCF','BED','TBI'} for p in people.values()):
        raise ValueError('Incomplete catalogue match')
    (OUT/'PUBLIC_SOURCES.json').write_text(json.dumps(people,indent=2)+'\n')
    return people

def stage(sample,source,kind):
    dest=HERE/'public'/sample
    dest.mkdir(exist_ok=True,parents=True)
    if kind=='truth':
        get(source['TBI'], dest/'truth.source.vcf.gz.tbi')
        get(source['BED'], dest/'truth.source.bed')
        url=source['VCF']+'##idx##'+str(dest/'truth.source.vcf.gz.tbi')
        for n,(a,b) in enumerate(PROTOCOL['windows_chr22_bed0'],1):
            output=dest/f'truth.{n}.vcf.gz'
            if Path(str(output)+'.tbi').exists():continue
            with (dest/f'truth.{n}.log').open('a') as log:
                subprocess.run(['bcftools','view','--no-version','-r',f'chr22:{a-1000000+1}-{b+1000000}','-Oz','-o',output,url],check=True,stderr=log,timeout=220)
                subprocess.run(['bcftools','index','-tf',output],check=True,stderr=log)
        return
    url,index_url=source[kind]
    index=dest/(kind+'.crai')
    get(index_url,index)
    for n,(a,b) in enumerate(PROTOCOL['windows_chr22_bed0'],1):
        bam=dest/f'{kind}.{n}.bam'
        stamp=dest/f'{kind}.{n}.json'
        if stamp.exists() and Path(str(bam)+'.bai').exists():continue
        tmp=dest/f'{kind}.{n}.partial.bam'
        with (dest/f'{kind}.{n}.log').open('a') as log:
            start=time.monotonic()
            command=['samtools','view','--no-PG','-@','1','-T',REF,'-X','-b','-o',tmp,url,index,f'chr22:{a-1000000+1}-{b+1000000}']
            subprocess.run(command,stderr=log,check=True,timeout=650)
            subprocess.run(['samtools','quickcheck',tmp],check=True,stderr=log)
            with pysam.AlignmentFile(tmp) as inp:
                header=inp.header.to_dict(); chrom=next(c for c in header['SQ'] if c['SN']=='chr22')
                observed=sorted({g['SM'] for g in header['RG']})
                if observed != [sample] or chrom['M5']!=REF_MD5 or chrom['LN']!=50818468:
                    raise ValueError(f'Unexpected read source identity {sample}/{kind}')
                if next(inp,None) is None:raise ValueError('Empty regional read set')
            tmp.replace(bam)
            subprocess.run(['samtools','index',bam],check=True,stderr=log)
            stamp.write_text(json.dumps(dict(sample=sample,kind=kind,window=n,url=url,index_url=index_url,reference_md5=REF_MD5,
                                             readgroups=len(header['RG']),bytes=bam.stat().st_size,sha256=hashlib.file_digest(bam.open('rb'),'sha256').hexdigest(),
                                             wall_seconds=time.monotonic()-start),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kinds',nargs='+',default=['wgs','wes','truth'])
    args=parser.parse_args(); people=sources(); errors=[]
    with ThreadPoolExecutor(12) as pool:
        tasks={pool.submit(stage,sample,src,k):(sample,k) for sample,src in people.items() for k in args.kinds}
        for future in as_completed(tasks):
            try: future.result(); print('Completed',tasks[future],flush=True)
            except Exception as error: errors.append((tasks[future],str(error)));print('Failed',tasks[future],str(error),flush=True)
    if errors:sys.exit(1)
