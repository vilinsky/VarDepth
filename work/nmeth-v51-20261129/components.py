"""Score fixed upstream outputs on the same confident intervals as the full caller."""
import os
from concurrent.futures import ThreadPoolExecutor
from score_external import HERE, PROTOCOL, score

def one(case):
    st=HERE/'study'/case
    for assay in ('hybrid','lowpass','wes','wgs'):
        sources=[('Native-filtered',st/'base'/assay/'calls.vcf.gz')]
        if assay=='wgs':
            sources += [('Before-WGS-assembly',st/'v48/wgs.vcf.gz'),('WGS-v50',st/'v50/wgs/cycle3.vcf.gz'),
                        ('GATK-HC',st/'assembly/gatk/calls.vcf.gz'),('Strelka2',st/'assembly/strelka/calls.vcf.gz')]
        if not all(p.is_file() for _,p in sources):raise FileNotFoundError(sources)
        score(assay,case,sources)
    print(case,flush=True)

if __name__=='__main__':
    os.environ['PATH']='/usr/local/opt/openjdk@17/bin:'+os.environ['PATH']
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one,[f'{s}-{w}' for w in (1,2) for s in PROTOCOL['external_donors']]))
