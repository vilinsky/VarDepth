"""Prepare an untouched HG003 chr22 interval for the high-depth refinement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import pysam

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pilot47'))
from prepare47 import bed_records, digest, inverse, write_bed
from run47 import invoke

CORE = (31_700_000, 34_200_000)
CONTEXT = (30_700_000, 35_200_000)
SOURCE = 'https://storage.googleapis.com/brain-genomics-public/research/sequencing/grch38/bam/novaseq/'
READS = {'wgs': SOURCE + 'wgs_pcr_free/30x/HG003.novaseq.pcr-free.30x.dedup.grch38.bam',
         'wes': SOURCE + 'wes_idt/100x/HG003.novaseq.wes_idt.100x.dedup.bam'}
TRUTH = ('https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/AshkenazimTrio/'
         'HG003_NA24149_father/NISTv4.2.1/GRCh38/HG003_GRCh38_1_22_v4.2.1_benchmark')
CONFIDENT = TRUTH + '_noinconsistent.bed'
CONFIDENT_MIRROR = CONFIDENT.replace('https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab',
                                     'https://giab.s3.amazonaws.com')


def reads(mode, source, d, log):
    bam = d / f'{mode}.bam'
    if not Path(str(bam) + '.bai').exists():
        invoke(['samtools', 'view', '--no-PG', '-bo', bam, source, region(CONTEXT)], log)
        invoke(['samtools', 'quickcheck', bam], log)
        invoke(['samtools', 'index', bam], log)
    with pysam.AlignmentFile(bam) as f:
        if {r.get('SM') for r in f.header.to_dict()['RG']} != {'HG003'}:
            raise ValueError(f'Unexpected HG003 {mode} sample')
        if f.get_reference_length('chr22') != 50_818_468:
            raise ValueError('The reads were aligned to an unexpected reference')
    return bam


def region(coords):
    return f'chr22:{coords[0] + 1}-{coords[1]}'


def depth(bam, coords, with_mask=False):
    cmd = ['samtools', 'depth', '-r', region(coords), '-s', '-q', '20', '-Q', '20',
           '-G', 'SUPPLEMENTARY', str(bam)]
    bases, spans = 0, []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as stream:
        for line in stream.stdout:
            _, position, n = line.split()
            bases += int(n)
            if with_mask and int(n) >= 10:
                start = int(position) - 1
                if spans and spans[-1][1] == start:
                    spans[-1][1] += 1
                else:
                    spans.append([start, start + 1])
        if stream.wait():
            raise RuntimeError('Depth calculation failed')
    return bases / (coords[1] - coords[0]), spans


def prepare(root):
    stage = root / 'study/hg003'
    d = stage / 'data'
    if (d / 'INPUTS.json').exists():
        raise FileExistsError(d)
    d.mkdir(parents=True, exist_ok=True)
    shared = root / 'study/confirm/data'
    for name in ('chr22.fa', 'chr22.fa.fai', 'chr22.b38.gmap.gz'):
        if not (d / name).exists():
            os.link(shared / name, d / name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(reads, mode, url, d, stage / f'{mode}.log') for mode, url in READS.items()]
        log = stage / 'data.log'
        # Region-only truth projection and full original confidence BED are independently retained.
        a = pool.submit(invoke, ['bcftools', 'view', '--no-version', '-r', region(CONTEXT),
                                 '-Oz', '-o', d / 'truth.vcf.gz', TRUTH + '.vcf.gz'], log)
        b = pool.submit(invoke, ['curl', '-fsSL', '--retry', '2', '--max-time', '150',
                                 '-o', stage / 'full-truth.bed.partial', CONFIDENT_MIRROR], log)
        for job in [*jobs, a, b]:
            job.result()
    (stage / 'full-truth.bed.partial').replace(stage / 'full-truth.bed')
    invoke(['bcftools', 'index', '-tf', d / 'truth.vcf.gz'], log)
    _, spans = depth(d / 'wes.bam', CONTEXT, True)
    write_bed(d / 'capture.bed', spans)
    write_bed(d / 'test.bed', [CORE])
    write_bed(d / 'confident.bed', bed_records(stage / 'full-truth.bed', *CONTEXT))
    write_bed(d / 'outside.bed', inverse(bed_records(d / 'capture.bed', *CORE, padding=100), *CORE))
    panel_src = stage / 'panel-source'
    if not (panel_src / 'panel.bcf.csi').is_file():
        invoke(['bash', root / 'base/benchmark/pilot46/prepare_panel46.sh', panel_src, region(CONTEXT)], log)
    for name in ('panel.bcf', 'panel.bcf.csi'):
        if not (d / name).exists():
            os.link(panel_src / name, d / name)
    data = {'sample': 'HG003', 'chrom': 'chr22', 'holdout_bed0': CORE, 'input_bed0': CONTEXT,
            'truth': {'vcf': TRUTH + '.vcf.gz', 'bed': CONFIDENT, 'bed_mirror': CONFIDENT_MIRROR,
                      'whole_bed_sha256': digest(stage / 'full-truth.bed')}, 'sources': READS,
            'mean_mq20_bq20_depth': {m: depth(d / f'{m}.bam', CORE)[0] for m in READS},
            'capture': 'empirical WES depth >=10, MQ/BQ >=20, mates de-duplicated',
            'data_sha256': {p.name: digest(p) for p in sorted(d.iterdir()) if p.is_file()}}
    (d / 'INPUTS.json').write_text(json.dumps(data, indent=2) + '\n')
    invoke([sys.executable, HERE.parent / 'pilot47/verify_panel.py', '--data', d,
            '--panel', d / 'panel.bcf', '--out', d / 'PANEL.json'], log)
    for name in ('scores', 'errors', 'tables'):
        (stage / name).mkdir(exist_ok=True)
    (stage / 'READY').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    prepare(parser.parse_args().root.resolve())
