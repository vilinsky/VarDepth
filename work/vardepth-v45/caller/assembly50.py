"""Reconcile WGS genotypes blockwise using VarDepth, two assemblies, and read evidence."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pysam

from reconcile47 import digest, pass_variant
from repeat49 import Block, collect_observations, footprint
from haplotypes49 import copies, distance, mix_log

CYCLES = {
    1: 'Reference-confidence veto for isolated short indels',
    2: 'Add biallelic indels supported by HaplotypeCaller',
    3: 'Replace the complete diploid block for complex indels and dosage changes',
    4: 'Extend HaplotypeCaller adjudication to isolated substitutions',
    5: 'Prefer concordant independently assembled diploid sequences',
    6: 'Use Strelka empirical SNP genotype quality in disagreements',
    7: 'Admit read-supported Strelka indels and reference blocks',
    8: 'Require stronger evidence for discordant repeat and multiallelic genotypes',
    9: 'Resolve disagreements with fragment-level haplotype likelihoods',
    10: 'Pool calibrated genotype-quality evidence with bounded fragment log likelihoods',
}
ASSAYS = ('wgs30', 'wes', 'lowpass', 'hybrid')


def metric(sample, *names):
    for name in names:
        if name in sample and sample[name] is not None:
            return sample[name]
    return 0


def variant_quality(rows, empirical):
    qs, depths, support = [], [], []
    for row in rows:
        call = row.samples[0]
        qs.append(metric(call, 'GQX', 'GQ') if empirical else metric(call, 'GQ'))
        ad = metric(call, 'AD')
        dp = metric(call, 'DP', 'MIN_DP') or (sum(v or 0 for v in ad) if ad else 0)
        depths.append(dp)
        gt = set(call['GT']) - {0}
        support.append(min(((ad[g] or 0) if ad and len(ad) > g else 0) for g in gt))
    return min(qs), min(depths), min(support)


def ref_track(filename, sample, chrom, lo, hi):
    values = np.zeros(hi - lo, dtype=np.uint8)
    with pysam.VariantFile(filename) as src:
        if list(src.header.samples) != [sample]:
            raise ValueError(f'Sample mismatch in {filename}')
        for r in src.fetch(chrom, lo, hi):
            c = r.samples[0]
            if (c.get('GT') != (0, 0) or set(r.filter) - {'PASS', '.'} or
                    min(metric(c, 'MIN_DP', 'DP', 'DPF'), metric(c, 'DP', 'MIN_DP', 'DPF')) < 7):
                continue
            q = metric(c, 'GQX', 'GQ')
            a, b = max(lo, r.start) - lo, min(hi, r.stop) - lo
            if b > a:
                values[a:b] = min(99, max(0, int(q)))
    return values


@dataclass
class Proposal:
    rows: list
    haps: frozenset
    q: int
    dp: int
    alt: int

    def reliable(self, quality, min_alt=3):
        return self.q >= quality and (not self.rows or self.dp >= 7 and self.alt >= min_alt)


def proposal(rows, chromseq, block, track, lo, empirical=False):
    seq = chromseq[block.start:block.stop]
    paths = frozenset(k for k, _ in copies(block.start, seq, rows))
    if rows:
        q, dp, alt = variant_quality(rows, empirical)
    else:
        q = int(track[block.start-lo:block.stop-lo].min()) if track is not None else 0
        dp, alt = 0, 0
    return Proposal(rows, paths, q, dp, alt)


def clusters(all_rows, reference, lo, hi):
    events = []
    for source, rows in enumerate(all_rows):
        for row in rows:
            a, b, indel = footprint(row, reference)
            events.append((a, b, indel, source, row))
    out = []
    for a, b, indel, source, row in sorted(events, key=lambda item: item[:4]):
        # Join overlapping equivalent placements and immediately adjacent indel/SNP edits.
        if out and (a < out[-1][1] or a == out[-1][1] and (out[-1][2] or indel)):
            prior = out[-1]
            prior[1] = max(prior[1], b)
            prior[2] |= indel
        else:
            out.append([a, b, indel, [[], [], []]])
        out[-1][3][source].append(row)
    return [(Block(a, b, indel), groups) for a, b, indel, groups in out]


def fragment_scores(proposals, observations):
    observed = [x for x in observations if x.direction == 'full' or len(x.sequence) >= 10]
    full = sum(x.direction == 'full' for x in observed)
    if full < 3 or len({x.start for x in observed}) < 3:
        return (0., 0., 0.), full
    paths = set().union(*(p.haps for p in proposals))
    dist = {seq: [distance(r, seq) for r in observed] for pair in paths for seq in pair}
    scores = {pair: sum((1. if r.direction == 'full' else .25) * mix_log(a, b)
                        for r, a, b in zip(observed, dist[pair[0]], dist[pair[1]])) for pair in paths}
    return tuple(max(scores[h] for h in p.haps) for p in proposals), full


def decision(cycle, blk, props, repeats, complex_gt, fragments, full):
    base, hc, st = props
    # Empty base callset is the status quo. Only an explicit confident gVCF interval can vote reference.
    simple = not complex_gt
    g_ok = hc.reliable(24, 3)
    choice = 0
    if blk.has_indel and not hc.rows and hc.reliable(28) and base.rows:
        choice = 1
    if ((cycle >= 2 and blk.has_indel and simple or cycle >= 3 and blk.has_indel)
            and hc.rows and g_ok):
        choice = 1
    if cycle >= 4 and not blk.has_indel and (hc.reliable(26, 3) if hc.rows else hc.reliable(35)):
        choice = 1
    if cycle < 5:
        return choice
    if hc.haps == st.haps and hc.reliable(12, 2) and st.reliable(12, 2):
        return 0 if base.haps == hc.haps else 2
    if cycle >= (7 if blk.has_indel else 6):
        if st.reliable(22 if st.rows else 32, 3):
            if st.rows or not hc.reliable(32, 5):
                choice = 2
        if cycle >= 8 and (repeats or complex_gt):
            if hc.haps == base.haps and hc.reliable(18) and not st.reliable(42, 6):
                choice = 0
            if st.haps == base.haps and st.reliable(15) and not hc.reliable(48, 6):
                choice = 0
            if (not base.rows and st.rows and not hc.rows and st.alt < 4 and st.q < 42):
                choice = 0
    if cycle == 9 and full >= 4:
        eligible = [i for i, p in enumerate(props) if i == 0 or p.reliable(12, 2)]
        best = max(eligible, key=lambda i: fragments[i])
        if fragments[best] - fragments[choice] >= (5 if repeats else 4):
            choice = best
    if cycle == 10:
        eligible = [i for i, p in enumerate(props) if i == 0 or p.reliable(8, 2)]
        peak = max(fragments[i] for i in eligible)
        def credibility(i):
            hap = props[i].haps
            # Genotype-quality channels are correlated. Cap each contribution and the read term.
            assembly = sum(weight * min(5.0, max(0., (p.q - 5) / 10))
                           for weight, p in zip((1., 1.18), (hc, st))
                           if p.haps == hap and p.reliable(8, 2))
            prior = (1.8 if base.rows else .65) if hap == base.haps else 0.
            read = max(-5., (fragments[i] - peak) * .50) if full >= 4 else 0.
            return assembly + prior + read
        best = max(eligible, key=credibility)
        if credibility(best) >= credibility(choice) + .35:
            choice = best
    return choice


def emit(header, original, method):
    record = header.new_record(contig=original.chrom, start=original.start, alleles=original.alleles)
    record.filter.add('PASS')
    record.qual = original.qual
    sample = original.samples[0]
    record.samples[0]['GT'] = sample['GT']
    # Assembled genotypes do not inherit the phase set of displaced VarDepth variants.
    record.samples[0].phased = False
    record.samples[0]['GQ'] = int(metric(sample, 'GQX', 'GQ'))
    record.samples[0]['DP'] = int(metric(sample, 'DP', 'MIN_DP'))
    record.info['VD50'] = method
    return record


def reference_valid(row, chromseq):
    return (0 <= row.start < row.stop <= len(chromseq) and
            chromseq[row.start:row.start + len(row.ref)] == row.ref)


def call_wgs(a, directory):
    lo, hi = a.bounds
    if not 0 <= lo < hi or not all((a.bam, a.reference, a.gatk, a.gatk_reference, a.strelka, a.strelka_reference)):
        raise ValueError('WGS requires a valid region, indexed BAM, FASTA, and both assembly VCF/gVCF pairs')
    with pysam.FastaFile(a.reference) as fa:
        chromseq = fa.fetch(a.chrom).upper()
    if hi > len(chromseq):
        raise ValueError('Window outside the FASTA')
    sources = []
    with ExitStack() as files:
        for path in (a.base, a.gatk, a.strelka):
            stream = files.enter_context(pysam.VariantFile(path))
            if list(stream.header.samples) != [a.sample]:
                raise ValueError(f'Sample mismatch in {path}')
            if not sources:
                header = stream.header.copy()
            # Include records that straddle the boundary so such clusters are left untouched.
            rows = [r for r in stream.fetch(a.chrom, max(0, lo-256), min(len(chromseq), hi+256)) if pass_variant(r)]
            if not all(reference_valid(row, chromseq) for row in rows):
                raise ValueError(f'Allele/FASTA mismatch in {path}')
            sources.append(rows)
    for key, typ in [('DP', 'Read depth'), ('GQ', 'Genotype quality')]:
        if key not in header.formats:
            header.formats.add(key, 1, 'Integer', typ)
    if 'VD50' in header.info:
        raise ValueError('The baseline already contains the assembly reconciliation tag')
    header.info.add('VD50', 1, 'String', 'Read-based assembly selected for this diploid block')
    htrack, strack = [ref_track(path, a.sample, a.chrom, lo, hi) for path in (a.gatk_reference, a.strelka_reference)]
    jobs = []
    for block, groups in clusters(sources, chromseq, lo, hi):
        if not (lo <= block.start < block.stop <= hi and block.stop - block.start <= 125 and
                6 <= block.start and block.stop + 6 <= len(chromseq)):
            continue
        if any(any((set(v) - set('ACGT')) or len(v) > 125 for v in (row.ref, *(row.alleles[i] for i in row.samples[0]['GT'])))
               for group in groups for row in group):
            continue
        props = [proposal(group, chromseq, block, track, lo, i == 2)
                 for i, (group, track) in enumerate(zip(groups, (None, htrack, strack)))]
        if not all(p.haps for p in props) or all(p.haps == props[0].haps for p in props):
            continue
        repeat = block.has_indel and block.stop - block.start >= max(
            (len(r.ref) for group in groups for r in group), default=1) + 3
        complex_gt = any(len(group) > 1 or any(len(set(r.samples[0]['GT']) - {0}) > 1 for r in group) for group in groups)
        jobs.append((block, props, repeat, complex_gt))
    with pysam.AlignmentFile(a.bam) as bam:
        ids = {rg.get('SM') for rg in bam.header.to_dict().get('RG', [])}
        if ids != {a.sample}:
            raise ValueError(f'BAM sample mismatch: {ids}')
        need_reads = bool(set(a.cycles) & {9, 10})
        readsets = collect_observations(bam, a.chrom, chromseq, [j[0] for j in jobs]) if need_reads else [[] for _ in jobs]
    removed = {k: set() for k in a.cycles}
    added = {k: [] for k in a.cycles}
    changes = {k: Counter() for k in a.cycles}
    def key(row):
        return row.start, row.alleles, row.samples[0]['GT']
    for (block, choices, repeat, complex_gt), obs in zip(jobs, readsets):
        reads, full = fragment_scores(choices, obs)
        for k in a.cycles:
            index = decision(k, block, choices, repeat, complex_gt, reads, full)
            donor = choices[index]
            if donor.haps == choices[0].haps:
                continue
            removed[k].update(key(row) for row in choices[0].rows)
            method = ('base', 'GATK', 'Strelka2')[index]
            added[k].extend(emit(header, row, method) for row in donor.rows)
            op = 'replace' if choices[0].rows and donor.rows else ('add' if donor.rows else 'remove')
            changes[k][f'{method}_{op}_' + ('indel_block' if block.has_indel else 'snp_block')] += 1
    # Preserve non-PASS records, records outside the selected windows, and unmodified genotypes.
    for k in a.cycles:
        destination = directory / f'cycle{k}.vcf.gz'
        with pysam.VariantFile(a.base) as basefile, pysam.VariantFile(destination, 'wz', header=header) as out:
            extra = iter(sorted(added[k], key=lambda r: r.start))
            nxt = next(extra, None)
            order = list(header.contigs)
            for row in basefile:
                while nxt is not None and (order.index(nxt.chrom), nxt.start) <= (order.index(row.chrom), row.start):
                    out.write(nxt)
                    nxt = next(extra, None)
                if row.chrom != a.chrom or not pass_variant(row) or key(row) not in removed[k]:
                    row.translate(header)
                    out.write(row)
            while nxt is not None:
                out.write(nxt)
                nxt = next(extra, None)
        pysam.tabix_index(str(destination), preset='vcf')
    return {'discordant_blocks': len(jobs), 'fragment_scoring': need_reads, 'changes': changes}


def run(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    if not a.cycles or len(set(a.cycles)) != len(a.cycles):
        raise ValueError('Expected distinct cycle numbers')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=a.out.parent) as scratch:
        dest = Path(scratch) / 'result'
        dest.mkdir()
        if a.assay == 'wgs30':
            if a.bounds is None:
                raise ValueError('WGS requires bounds')
            details = call_wgs(a, dest)
        else:
            with pysam.VariantFile(a.base) as vcf:
                if list(vcf.header.samples) != [a.sample] or vcf.index is None:
                    raise ValueError('Protected assay needs an indexed single-sample baseline')
            details = {'route': 'v48'}
            for k in a.cycles:
                for ext in ('', '.tbi'):
                    shutil.copyfile(str(a.base) + ext, dest / (f'cycle{k}.vcf.gz' + ext))
        receipt = {'assay': a.assay, 'sample': a.sample, 'cycles': a.cycles, 'wall_seconds': time.monotonic()-start,
                   'baseline_sha256': digest(a.base), **details,
                   'output_sha256': {p.name: digest(p) for p in sorted(dest.iterdir())}}
        (dest / 'RUN.json').write_text(json.dumps(receipt, indent=2) + '\n')
        dest.rename(a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('bam', 'reference', 'gatk', 'gatk-reference', 'strelka', 'strelka-reference'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--assay', required=True, choices=ASSAYS)
    p.add_argument('--sample', required=True)
    p.add_argument('--chrom', default='chr22')
    p.add_argument('--bounds', nargs=2, type=int)
    p.add_argument('--cycles', nargs='+', type=int, required=True, choices=tuple(CYCLES))
    run(p.parse_args())
