"""Route normalized unphased genotypes by the registered target; run a matched archived comparison."""
import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import pysam

def route(inside, outside, bed, dest, sample):
    edges = []
    for line in Path(bed).read_text().splitlines():
        chrom, a, b, *_ = line.split()
        if chrom == 'chr22':
            edges.append((int(a), int(b)))
    edges.sort()
    if any(right > start for (_, right), (start, _) in zip(edges, edges[1:])):
        raise ValueError('Unmerged target mask')
    starts = [a for a, b in edges]
    hdr = pysam.VariantHeader()
    hdr.contigs.add('chr22',length=50818468)
    hdr.formats.add('GT',1,'String','Unphased diploid genotype')
    hdr.add_sample(sample)
    records = []
    counts = {}
    for path, expect in [(inside, True), (outside, False)]:
        n = 0
        with pysam.VariantFile(path) as data:
            if list(data.header.samples) not in ([sample], ['NA12878'] if sample == 'HG001' else [sample]):
                raise ValueError(f'Sample mismatch in {path}')
            for row in data.fetch('chr22'):
                i = bisect_right(starts, row.start) - 1
                if (i >= 0 and row.start < edges[i][1]) != expect:
                    continue
                rec = hdr.new_record(contig='chr22', start=row.start, alleles=row.alleles)
                rec.samples[0]['GT'] = tuple(sorted(row.samples[0]['GT']))
                rec.filter.add('PASS')
                records.append(rec)
                n += 1
        counts['on_target' if expect else 'off_target'] = n
    with pysam.VariantFile(dest,'wz',header=hdr) as out:
        for row in sorted(records, key=lambda r: (r.start,r.ref,r.alts)):
            out.write(row)
    pysam.tabix_index(str(dest), preset='vcf', force=True)
    return counts

def historical(project):
    archive = project/'outputs/development-v48/results/study/confirm'
    bench = project/'work/vardepth-v45/benchmark'
    sys.path.insert(0, str(bench/'pilot51'))
    from symmetric import normalized
    scratch = project/'work/nmeth-v51-20261129/HG001'
    data = scratch/'data'
    out = project/'outputs/nmeth-v51-20261129/historical/HG001'
    data.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    fa = project/'work/neural-data/reference/chr22.fa'
    for name in ('INPUTS.json','confident.bed','capture.bed','outside.bed','test.bed','chr22.fa','chr22.fa.fai'):
        src = (fa.parent if name.startswith('chr22.fa') else archive/'data')/name
        if not (data/name).exists():
            (data/name).symlink_to(src)
    sources = {'truth': project/'outputs/development-v50/results/study/dev001/data/truth.vcf.gz',
               'VarDepth': archive/'trials/v48/hybrid.vcf.gz','DeepVariant-WES':archive/'deepvariant/wes/calls.vcf.gz',
               'DeepVariant-hybrid':archive/'deepvariant/hybrid/calls.vcf.gz','QUILT2-hybrid':archive/'quilt2/hybrid/calls.vcf.gz'}
    def normalize(item):
        label, src = item
        dst = (data if label=='truth' else scratch)/(label+'.vcf.gz')
        if not Path(str(dst)+'.tbi').exists():
            normalized(src,dst,fa)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(normalize,sources.items()))
    combo = scratch/'DeepVariant-WES-plus-QUILT2.vcf.gz'
    counts = route(scratch/'DeepVariant-WES.vcf.gz',scratch/'QUILT2-hybrid.vcf.gz',data/'capture.bed',combo,'HG001')
    (out/'routing-counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    def score(label):
        target=out/(label+'.json')
        if target.exists():
            return
        subprocess.run([sys.executable,bench/'pilot47/score47.py','--root',scratch,'--program',bench,'--sdf',
                        fa.parent/'chr22.sdf','--jar', project/'work/neural-v03/bin/rtg-tools-3.13/RTG.jar',
                        '--source',scratch/(label+'.vcf.gz'),'--coverage','hybrid','--method',label,'--output',target],check=True)
    os.environ['PATH']='/usr/local/opt/openjdk@17/bin:'+os.environ['PATH']
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(score,[label for label in sources if label!='truth']+[combo.name[:-7]]))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    historical(parser.parse_args().project.resolve())
