"""Matched, truth-blind WGS assembly and reference-confidence inputs for VarDepth v50."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pysam

PILOTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOTS / 'pilot47'))
from prepare47 import digest
from rounds47 import wait_for
from run47 import invoke

GATK = 'broadinstitute/gatk:4.6.2.0'
STRELKA_SHA = 'bde30e34e06548c876ff63658efd3d7e6a2e7b465909243ab7e2ed599f83312b'
FULL_REFERENCE = 'https://s3.amazonaws.com/1000genomes/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa'


def gatk(root, data, out, interval, log, cpu):
    img = json.loads(subprocess.check_output(['sudo', 'docker', 'image', 'inspect', GATK]))[0]
    cmd = ['sudo', 'docker', 'run', '--rm', '--network', 'none', '--cpuset-cpus', cpu,
           '--memory', '5g', '--user', f'{os.getuid()}:{os.getgid()}', '--workdir', '/out']
    for file in ('chr22.fa', 'chr22.fa.fai', 'chr22.dict', 'wgs.bam', 'wgs.bam.bai'):
        cmd += ['-v', f'{data / file}:/in/{file}:ro']
    cmd += ['-v', f'{out}:/out', '--entrypoint', '/gatk/gatk', img['Id'],
            '--java-options', '-Xmx3g -XX:ActiveProcessorCount=2']
    base = ['-R', '/in/chr22.fa', '-L', interval, '--disable-sequence-dictionary-validation', 'true']
    if not (out / 'reference.g.vcf.gz.tbi').exists():
        invoke(cmd + ['HaplotypeCaller', *base, '-I', '/in/wgs.bam', '-ERC', 'GVCF',
                      '--native-pair-hmm-threads', '2', '-O', '/out/reference.g.vcf.gz'], log)
    invoke(cmd + ['GenotypeGVCFs', *base, '-V', '/out/reference.g.vcf.gz', '-O', '/out/calls.vcf.gz'], log)
    return {'image': img['Id'], 'digests': img['RepoDigests']}


def strelka(root, data, out, interval, log, cpu):
    ref = root / 'fullref/genome.fa'
    with pysam.FastaFile(ref) as full, pysam.AlignmentFile(data / 'wgs.bam') as bam:
        lengths = dict(zip(full.references, full.lengths))
        missing = {k: v for k, v in zip(bam.references, bam.lengths) if lengths.get(k) != v}
        if missing:
            raise ValueError(f'Full reference does not match BAM (first five): {list(missing.items())[:5]}')
        ref_md5 = hashlib.md5(full.fetch('chr22').upper().encode()).hexdigest()
        if ref_md5 != 'ac37ec46683600f808cdd41eac1d55cd':
            raise ValueError('Strelka chr22 reference mismatch')
    config = root / 'strelka/bin/configureStrelkaGermlineWorkflow.py'
    run = out / 'run'
    runner = run / 'runWorkflow.py'
    if not runner.is_file():
        invoke(['python2', config, '--bam', data / 'wgs.bam', '--referenceFasta', ref,
                '--region', interval, '--disableSequenceErrorEstimation', '--runDir', run], log, cpu)
    invoke(['python2', runner, '-m', 'local', '-j', '2', '--memGb', '4'], log, cpu)
    for product, source in [('calls.vcf.gz', 'variants.vcf.gz'), ('reference.g.vcf.gz', 'genome.S1.vcf.gz')]:
        for suffix in ('', '.tbi'):
            target = out / (product + suffix)
            if not target.exists():
                os.link(run / 'results/variants' / (source + suffix), target)
    return {'version': '2.9.10', 'archive_sha256': STRELKA_SHA, 'full_reference': FULL_REFERENCE,
            'chr22_md5': ref_md5, 'region_error_model': 'packaged static indel model, EVS enabled'}


def one(root, name, mode, cpu):
    study = root / 'study' / name
    wait_for([study / 'READY'])
    data, out = study / 'data', study / 'assembly' / mode
    out.mkdir(parents=True, exist_ok=True)
    flag = out / 'COMPLETE.json'
    if flag.exists():
        return
    setup = json.loads((data / 'INPUTS.json').read_bytes())
    lo, hi = setup['holdout_bed0']
    interval = f'chr22:{lo - 256 + 1}-{hi + 256}'
    then = time.monotonic()
    details = (gatk if mode == 'gatk' else strelka)(root, data, out, interval, out / 'run.log', cpu)
    elapsed = time.monotonic() - then
    outputs = {}
    for filename in ('calls.vcf.gz', 'reference.g.vcf.gz'):
        with pysam.VariantFile(out / filename) as vcf:
            if list(vcf.header.samples) != [setup['sample']] or next(vcf.fetch('chr22', lo, hi), None) is None:
                raise ValueError(f'Unexpected or empty {filename}')
        outputs[filename] = digest(out / filename)
    doc = {'sample': setup['sample'], 'interval': interval, 'wall_seconds': elapsed,
           'wgs_sha256': setup['data_sha256']['wgs.bam'], 'outputs': outputs, **details}
    tmp = flag.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=2) + '\n')
    tmp.replace(flag)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--labels', nargs='+', default=['dev001', 'dev003', 'dev004', 'holdout'])
    p.add_argument('--methods', nargs='+', default=['gatk', 'strelka'])
    a = p.parse_args()
    root = a.root.resolve()
    if 'strelka' in a.methods and digest(root / 'strelka.tar.bz2') != STRELKA_SHA:
        raise ValueError('Strelka package checksum mismatch')
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(one, root, label, mode, cpus)
                for index, label in enumerate(a.labels)
                for mode, cpus in [('gatk', ('18-19', '22-23')[index % 2]),
                                   ('strelka', ('20-21', '16-17')[index % 2])] if mode in a.methods]
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as e:
                print(repr(e), flush=True)
                errors.append(str(e))
    if errors:
        raise RuntimeError(errors)
