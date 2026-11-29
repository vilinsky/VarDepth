"""Install local links, run the sample or compare its unphased genotypes with the reference output."""
import argparse
from collections import Counter
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
W=ROOT/'work/nmeth-v51-20261129'
CASE='HG00097-1'
CALL=W/'study'/CASE/'v51/hybrid/calls.vcf.gz'

def genotype_counts(vcf):
    import pysam
    result=Counter()
    with pysam.VariantFile(vcf) as stream:
        if list(stream.header.samples)!=['HG00097']:raise ValueError('Sample mismatch')
        for row in stream:
            gt=row.samples[0].get('GT')
            if set(row.filter)-{'PASS','.'} or not gt or None in gt or len(gt)!=2 or not any(gt):continue
            key=(row.chrom,str(row.pos),row.ref,*sorted(row.alleles[g] for g in gt))
            result[key]+=1
    return result

def setup():
    base=W/'base'
    if not base.exists():base.symlink_to(ROOT/'work/vardepth-v45',target_is_directory=True)
    for name in ('GLIMPSE2_phase','GLIMPSE2_split_reference'):
        path=shutil.which(name)
        if not path:raise SystemExit(f'{name} must be on PATH')
        dest=W/'package'/name
        if not dest.exists():dest.symlink_to(Path(path).resolve())
    for name in ('samtools','bcftools','freebayes','pkg-config','c++'):
        if not shutil.which(name):raise SystemExit(f'{name} must be on PATH')
    for line in (ROOT/'DEMO-INPUT-SHA256.txt').read_text().splitlines():
        expected,relative=line.split('  ',1)
        with (ROOT/relative).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError(relative)

def check(platform):
    before=Counter()
    with gzip.open(ROOT/'expected'/f'{platform}-genotypes.tsv.gz','rt') as expected:
        for row in expected:
            *fields,count=row.rstrip('\n').split('\t');before[tuple(fields)]=int(count)
    after=genotype_counts(CALL);miss=sum((before-after).values());added=sum((after-before).values())
    print(f'{sum(before.values())} expected, {sum(after.values())} observed, {miss} expected-only, {added} observed-only')
    return 0 if not(miss or added) else 1
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['run','check']);p.add_argument('--platform',choices=['linux','macos'],default='linux')
    a=p.parse_args()
    if a.action=='run':
        setup()
        env=dict(os.environ,VARDEPTH_BUILD_PANEL_IO='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,W/'run_study.py','--sets',CASE,'--modes','hybrid','--jobs','1'],check=True,env=env)
    sys.exit(check(a.platform))
