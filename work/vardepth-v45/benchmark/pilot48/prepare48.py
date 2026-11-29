"""Prepare a read-matched HG001 pilot on chr22 from indexed public alignments."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pysam

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pilot47'))
from prepare47 import bed_records, digest, inverse, write_bed

SAMPLE = 'HG001'
ALIAS = 'NA12878'
CHROM = 'chr22'
TEST = (24_000_000, 28_000_000)
CONTEXT = (23_000_000, 29_000_000)
WGS = 'https://s3.amazonaws.com/1000genomes/1000G_2504_high_coverage/data/ERR3239334/NA12878.final.cram'
WES = ('https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/'
       'data/CEU/NA12878/exome_alignment/NA12878.alt_bwamem_GRCh38DH.20150826.CEU.exome.cram')
FRACTIONS = {'lowpass': '0.035', 'wgs2': '0.075', 'wgs8': '0.275'}
SEED = '97'


def run(*args):
    subprocess.run([str(x) for x in args], check=True)


def extract(name, url, reference, source, output):
    run('samtools', 'quickcheck', source)
    with pysam.AlignmentFile(source) as reads:
        header = reads.header.to_dict()
    target = next(sq for sq in header['SQ'] if sq['SN'] == CHROM)
    with pysam.FastaFile(reference) as fa:
        seq = fa.fetch(CHROM).upper().encode()
    if target['LN'] != len(seq) or target.get('M5') != hashlib.md5(seq).hexdigest():
        raise ValueError(f'CRAM and GRCh38 chr22 differ in {name}')
    groups = header['RG']
    if {r.get('SM') for r in groups} != {ALIAS}:
        raise ValueError(f'Unexpected sample in the public {name} data')
    for group in groups:
        group['SM'] = SAMPLE
        group['PL'] = group['PL'].upper()
        group['LB'] = name + ':' + (group.get('LB') or group['ID'])
    with (output.parent / f'{name}.sam').open('w') as f:
        f.write(str(pysam.AlignmentHeader.from_dict(header)))
    with output.open('wb') as f:
        subprocess.run(['samtools', 'reheader', str(output.parent / f'{name}.sam'), str(source)],
                       stdout=f, check=True)
    run('samtools', 'index', output)
    return {'cram': url, 'crai': url + '.crai', 'sliced_bam_sha256': digest(source),
            'chr22_md5': target['M5'], 'read_groups': len(groups),
            'header_samples': [ALIAS], 'vcf_sample': SAMPLE}


def effect_mask(bam, output):
    """Use an outcome-independent depth mask when the historic bait design is unavailable."""
    start = last = None
    spans = []
    cmd = ['samtools', 'depth', '-r', f'{CHROM}:{CONTEXT[0]+1}-{CONTEXT[1]}', '-s',
           '-q', '20', '-Q', '20', '-G', 'SUPPLEMENTARY', str(bam)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as service:
        for line in service.stdout:
            _, position, depth = line.split()
            if int(depth) < 10:
                continue
            pos = int(position) - 1
            if last is not None and pos != last + 1:
                spans.append((start, last + 1))
                start = None
            if start is None:
                start = pos
            last = pos
        if service.wait():
            raise RuntimeError('WES coverage command failed')
    if last is not None:
        spans.append((start, last + 1))
    if not spans:
        raise ValueError('No WES depth intervals meet the registered threshold')
    write_bed(output, spans)


def depth(bam, region):
    # One overlapping mate is counted. The divisor includes uncovered positions.
    bases = 0
    cmd = ['samtools', 'depth', '-r', f'{CHROM}:{region[0]+1}-{region[1]}',
           '-s', '-q', '20', '-Q', '20', '-G', 'SUPPLEMENTARY', str(bam)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as service:
        for line in service.stdout:
            bases += int(line.split()[2])
        if service.wait():
            raise RuntimeError(f'Samtools depth failed on {bam.name}')
    return bases / (region[1] - region[0])


def prepare(dest, shared, truth, source_dir):
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    for name in ('chr22.fa', 'chr22.fa.fai', 'chr22.b38.gmap.gz'):
        os.link(shared / name, dest / name)
    sources = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(extract, name, url, dest / 'chr22.fa', source_dir / f'source-{name}.bam',
                                  dest / f'{name}.bam') for name, url in [('wgs', WGS), ('wes', WES)]}
        for name, job in jobs.items():
            sources[name] = job.result()
    for mode, fraction in FRACTIONS.items():
        fn = dest / f'{mode}.bam'
        run('samtools', 'view', '--no-PG', '-b', '--subsample', fraction, '--subsample-seed', SEED,
            '-o', fn, dest / 'wgs.bam')
        run('samtools', 'index', fn)
    hybrid = dest / 'hybrid.bam'
    run('samtools', 'merge', '--no-PG', '-o', hybrid, dest / 'lowpass.bam', dest / 'wes.bam')
    run('samtools', 'index', hybrid)
    evidence = {}
    for bam in sorted(dest.glob('*.bam')):
        with pysam.AlignmentFile(bam) as f:
            counts = Counter(r.get('LB') for r in f.header.to_dict()['RG'])
            if bam == hybrid and {lib.split(':')[0] for lib in counts} != {'wgs', 'wes'}:
                raise ValueError('Hybrid read groups did not preserve the distinct WGS and WES libraries')
        evidence[bam.stem] = depth(bam, TEST)
    truth_vcf = truth / 'HG001.truth.vcf.gz'
    run('bcftools', 'view', '--no-version', '-r', f'{CHROM}:{CONTEXT[0]+1}-{CONTEXT[1]}',
        '-Oz', '-o', dest / 'truth.vcf.gz', truth_vcf)
    run('bcftools', 'index', '-t', dest / 'truth.vcf.gz')
    confident = bed_records(truth / 'HG001.truth.bed', *CONTEXT)
    write_bed(dest / 'confident.bed', confident)
    write_bed(dest / 'test.bed', [TEST])
    mask = dest / 'capture.bed'
    effect_mask(dest / 'wes.bam', mask)
    write_bed(dest / 'outside.bed', inverse(bed_records(mask, *TEST, padding=100), *TEST))
    receipt = {'sample': SAMPLE, 'chrom': CHROM, 'holdout_bed0': TEST, 'input_bed0': CONTEXT,
               'sources': sources, 'fraction_and_seed': {'fractions': FRACTIONS, 'seed': int(SEED)},
               'mean_mq20_bq20_depth': evidence, 'capture': 'empirical WES depth >=10, MQ/BQ >=20, mate-overlap removed',
               'truth': {'release': 'GIAB HG001 GRCh38 v4.2.1', 'input_vcf_sha256': digest(truth_vcf),
                         'input_bed_sha256': digest(truth / 'HG001.truth.bed')},
               'data_sha256': {p.name: digest(p) for p in sorted(dest.iterdir()) if not p.name.endswith('.sam')}}
    (dest / 'INPUTS.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dest', 'reference', 'truth', 'source-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.dest, args.reference, args.truth, args.source_dir)
