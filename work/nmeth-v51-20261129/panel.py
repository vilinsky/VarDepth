"""Extract and phase two independent HGDP reference panels from unphased genotypes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from stage_public import HERE, PROTOCOL, REF, OUT, get

URL='https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.full.chr22.vcf.gz'
BCF='/usr/local/bin/bcftools' if Path('/usr/local/opt/bcftools/libexec/bcftools').is_dir() else 'bcftools'
ENV=os.environ.copy()
if BCF.startswith('/'):
    ENV['BCFTOOLS_PLUGINS']='/usr/local/opt/bcftools/libexec/bcftools'
JAVA='/usr/local/opt/openjdk@17/bin/java' if Path('/usr/local/opt/openjdk@17/bin/java').exists() else 'java'

def run(n):
    a,b=PROTOCOL['windows_chr22_bed0'][n-1]
    d=HERE/'panel'/str(n);d.mkdir(exist_ok=True,parents=True)
    receipt=OUT/f'HGDP_PANEL_{n}.json'
    if receipt.is_file() and (d/'panel.bcf.csi').is_file() and json.loads(receipt.read_bytes()).get('allele_counts_recomputed'):return
    with (d/'build.log').open('a') as log:
        def command(argv):subprocess.run(argv,check=True,stderr=log,stdout=log,env=ENV)
        if not (d/'input.bcf').is_file():
            command([BCF,'view','--no-version','-r',f'chr22:{a-1000000+1}-{b+1000000}','-m2','-M2','-v','snps,indels','-f','PASS,.',
                     '-Ob','-o',d/'input.tmp',URL+'##idx##'+str(HERE/'hgdp.tbi')]);(d/'input.tmp').replace(d/'input.bcf')
        if not (d/'unphased.vcf.gz').is_file():
            command([BCF,'+fill-tags',d/'input.bcf','-Ob','-o',d/'count.bcf','--','-t','AC,AN,F_MISSING'])
            command([BCF,'view','-i','INFO/F_MISSING<=0.05 && AC>=2 && AN-AC>=2 && STRLEN(REF)<=51 && STRLEN(ALT)<=51',d/'count.bcf','-Ob','-o',d/'qc.bcf'])
            command([BCF,'norm','--check-ref','e','-f',REF,'-d','exact','-Ob','-o',d/'norm.bcf',d/'qc.bcf'])
            command([BCF,'annotate','-x','INFO,^FORMAT/GT','-Ob','-o',d/'gt.bcf',d/'norm.bcf'])
            command([BCF,'+setGT',d/'gt.bcf','-Oz','-o',d/'tmp.vcf.gz','--','-t','a','-n','u']);(d/'tmp.vcf.gz').replace(d/'unphased.vcf.gz')
        if not (d/'phased.vcf.gz').is_file():
            command([JAVA,'-Xmx4g','-jar',HERE/'beagle.jar','gt='+str(d/'unphased.vcf.gz'),'out='+str(d/'phasing-work'),'nthreads=3','seed=51'])
            (d/'phasing-work.vcf.gz').replace(d/'phased.vcf.gz')
        command([BCF,'reheader','--fai',str(REF)+'.fai','-o',d/'declared.vcf.gz',d/'phased.vcf.gz'])
        command([BCF,'+fill-tags',d/'declared.vcf.gz','-Ob','-o',d/'with-allele-counts.bcf','--','-t','AC,AN,AF'])
        command([BCF,'index','-f',d/'with-allele-counts.bcf'])
        (d/'with-allele-counts.bcf').replace(d/'panel.bcf')
        (d/'with-allele-counts.bcf.csi').replace(d/'panel.bcf.csi')
    names=subprocess.check_output([BCF,'query','-l',d/'panel.bcf'],text=True).splitlines()
    if set(names)&set(PROTOCOL['external_donors']) or len(names)!=len(set(names)):
        raise ValueError('Panel identity collision')
    types=subprocess.check_output([BCF,'query','-f','%TYPE\n',d/'panel.bcf'],text=True).splitlines()
    from collections import Counter
    counts=dict(Counter(types))
    if not counts.get('SNP',0) or not counts.get('INDEL',0):raise ValueError(f'Incomplete panel: {counts}')
    payload=dict(source=URL,window=n,context=[a-1000000,b+1000000],members=len(names),membership_sha256=hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest(),
                 exact_test_ids_in_panel=[],sites=counts,source_phase_discarded=True,external_phasing_reference=None,allele_counts_recomputed=True,beagle_sha256=hashlib.file_digest((HERE/'beagle.jar').open('rb'),'sha256').hexdigest(),
                 panel_sha256=hashlib.file_digest((d/'panel.bcf').open('rb'),'sha256').hexdigest())
    receipt.write_text(json.dumps(payload,indent=2)+'\n')
    print(n,len(names),counts,flush=True)

if __name__=='__main__':
    get(URL+'.tbi',HERE/'hgdp.tbi')
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,[1,2]))
