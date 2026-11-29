"""Build immutable, coordinate-preserving regional samples from public GIAB inputs."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pysam

MODES = ('lowpass', 'wgs2', 'wgs8', 'wgs', 'wes', 'hybrid')
CHROM = 'chr22'


def digest(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for data in iter(lambda: stream.read(1 << 20), b''):
            h.update(data)
        return h.hexdigest()


def bed_records(path, start, stop, padding=0):
    with Path(path).open() as stream:
        intervals = []
        for line in stream:
            fields = line.split()
            if not fields or fields[0] != CHROM:
                continue
            left, right = int(fields[1]), int(fields[2])
            left, right = max(start, left-padding), min(stop, right+padding)
            if left < right:
                intervals.append((left, right))
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


def inverse(spans, start, stop):
    result = []
    for left, right in spans:
        if start < left:
            result.append((start,left))
        start = right
    if start < stop:
        result.append((start,stop))
    return result


def write_bed(path, spans):
    path.write_text(''.join(f'{CHROM}\t{a}\t{b}\n' for a,b in spans))


def prepare(source, destination, protocol):
    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    known = {v['file']:v['sha256'] for v in json.loads((source/'input_verification.json').read_bytes())['files']}
    map_names = ['chr22.fa','chr22.fa.fai','chr22.b38.gmap.gz']
    wanted = set(map_names) | {'idt_capture.grch38.bed'}
    inputs = {}
    for region in protocol['regions0'].values():
        sample = region['sample']
        inputs[sample] = {'wgs':sample+'.wgs.bam', 'wes':sample+'.wes.bam',
                          'lowpass':sample+'.p0.05.seed17.low.bam',
                          'hybrid':sample+'.p0.05.seed17.merged.bam'}
        wanted |= set(inputs[sample].values()) | {sample+'.truth.vcf.gz',sample+'.truth.bed'}
    wanted |= {n+'.bai' for n in wanted if n.endswith('.bam')} | {n+'.tbi' for n in wanted if n.endswith('.vcf.gz')}
    checked = {}
    for name in sorted(wanted):
        checked[name] = digest(source/name)
        if name in known and checked[name] != known[name]:
            raise ValueError('SHA-256 differs from archived input for '+name)
    destination.mkdir(parents=True)
    shared = destination/'reference'; shared.mkdir()
    for name in map_names:
        shutil.copy2(source/name,shared/name)
    report = {'reference_sha256': checked['chr22.fa'], 'inputs_verified': checked, 'regions':{}}
    for key,region in protocol['regions0'].items():
        sample = region['sample']; start, stop = region['assessed']; left, right = region['context']
        out = destination/key/'data'; out.mkdir(parents=True)
        # Keep the shared reference accessible from workflows using the standard data layout.
        for name in map_names:
            os.link(shared/name,out/name)
        for mode,name in inputs[sample].items():
            target = out/(mode+'.bam')
            with pysam.AlignmentFile(source/name) as bam, pysam.AlignmentFile(target,'wb',header=bam.header) as writer:
                samples = {g['SM'] for g in bam.header.to_dict()['RG']}
                if samples != {sample}:
                    raise ValueError(f'Unexpected read groups {samples} in {name}')
                for read in bam.fetch(CHROM,left,right):
                    writer.write(read)
            pysam.index(str(target))
        for mode, fraction in [('wgs2','0.10'),('wgs8','0.35')]:
            target = out/(mode+'.bam')
            subprocess.run(['samtools','view','-b','--subsample',fraction,'--subsample-seed','73','-o',target,out/'wgs.bam'],check=True)
            pysam.index(str(target))
        with pysam.VariantFile(source/(sample+'.truth.vcf.gz')) as calls:
            truth = out/'truth.vcf.gz'
            with pysam.VariantFile(truth,'wz',header=calls.header) as writer:
                for record in calls.fetch(CHROM,left,right):
                    writer.write(record)
        pysam.tabix_index(str(truth),preset='vcf')
        confident = bed_records(source/(sample+'.truth.bed'),left,right)
        capture = bed_records(source/'idt_capture.grch38.bed',left,right)
        padded = bed_records(source/'idt_capture.grch38.bed',start,stop,100)
        for name,spans in [('test',[(start,stop)]),('confident',confident),('capture',capture),('outside',inverse(padded,start,stop))]:
            write_bed(out/(name+'.bed'),spans)
        receipt = dict(region,holdout_bed0=[start,stop],input_bed0=[left,right],data_sha256={p.name:digest(p) for p in sorted(out.iterdir())})
        (out/'INPUTS.json').write_text(json.dumps(receipt,indent=2)+'\n')
        report['regions'][key]=receipt
    (destination/'INPUTS.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','dest','protocol'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    prepare(a.source,a.dest,json.loads(a.protocol.read_bytes()))
