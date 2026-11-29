"""Independent bcftools normalization of truth and every query before paired RTG scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import pysam

from study import BENCH, LABELS


def normalized(source, dest, fa):
    dest.parent.mkdir(parents=True, exist_ok=True)
    projected=dest.with_suffix('.gt.gz')
    with pysam.VariantFile(source) as src:
        header=pysam.VariantHeader()
        header.contigs.add('chr22',length=50_818_468)
        header.formats.add('GT',1,'String','Diploid genotype')
        header.add_sample(next(iter(src.header.samples)))
        with pysam.VariantFile(projected,'wz',header=header) as out:
            for row in src.fetch('chr22'):
                s=row.samples[0]; gt=s.get('GT')
                if not gt or len(gt)!=2 or None in gt or not any(gt) or set(row.filter)-{'PASS','.'}:
                    continue
                ids=[0,*sorted(set(gt)-{0})]
                rec=out.new_record(contig=row.chrom,start=row.start,alleles=tuple(row.alleles[i] for i in ids))
                rec.filter.add('PASS')
                rec.samples[0]['GT']=tuple(ids.index(i) for i in gt)
                rec.samples[0].phased=s.phased
                out.write(rec)
    with dest.with_suffix('.log').open('w') as log:
        subprocess.run(['bcftools','norm','--no-version','-f',fa,'--check-ref','e',
                        '-Oz','-o',dest,projected],check=True,stderr=log)
        subprocess.run(['bcftools','index','-t',dest],check=True,stderr=log)
    projected.unlink()


def run(a,label):
    root=a.archive/('measured30/study/holdout' if label=='HG006' else 'study/'+LABELS[label])
    staged=a.scratch/'study'/label/'data'
    work=a.scratch/'symmetric'/label
    data=work/'data'
    normalized(staged/'truth.vcf.gz',data/'truth.vcf.gz',a.fa)
    for name in ('INPUTS.json','confident.bed','capture.bed','outside.bed','chr22.fa','chr22.fa.fai'):
        (data/name).symlink_to((staged/name).resolve())
    fixed='c%02d'%json.loads((a.out/'FREEZE.json').read_bytes())['cycle']
    sources={'v50':root/'v50-wgs/cycle3.vcf.gz','v51':a.out/'calls'/label/fixed/'calls.vcf.gz'}
    if label=='HG006':
        sources.update(DeepVariant=root/'deepvariant/wgs/calls.vcf.gz',
                       GATK=root/'assembly/gatk/calls.vcf.gz',Strelka=root/'assembly/strelka/calls.vcf.gz')
    for name,path in sources.items():
        vcf=work/(name+'.vcf.gz')
        normalized(path,vcf,a.fa)
        score=a.out/'symmetric'/label/(name+'.json')
        subprocess.run([sys.executable,BENCH/'pilot47/score47.py','--root',work,'--program',BENCH,'--sdf',a.sdf,
                        '--jar',a.jar,'--coverage','wgs','--method','symmetric-'+name,'--source',vcf,
                        '--output',score,'--keep-errors',a.out/'symmetric-errors'/label/name],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('archive','out','scratch','fa','sdf','jar'):
        p.add_argument('--'+opt,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('labels',nargs='+',choices=list(LABELS))
    a=p.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda label:run(a,label),a.labels))
