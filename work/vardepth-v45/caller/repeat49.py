"""Resolve short, read-spanned WGS haplotypes and their diploid genotypes."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import time

import pysam

from reconcile47 import digest, pass_variant
from context47 import DNA, gap_candidates, reference_span, small_key, supports_read
from haplotypes49 import Edit, choose, copies, de_novo, deduplicate, novel_pairs, observe, render
from split_context47 import private_projector, primitives, reconstruction


@dataclass(frozen=True)
class Trial:
    cigar: bool
    assembly: bool
    partial: bool
    use_gatk: bool
    margin: int
    minimum_alt: int
    minimum_depth: int


TRIALS = (
    Trial(False, False, False, False, 16, 4, 10),
    Trial(True, False, False, False, 14, 4, 9),
    Trial(True, True, False, False, 14, 3, 8),
    Trial(True, True, True, False, 12, 3, 7),
    Trial(True, True, True, True, 13, 3, 7),
)


@dataclass(frozen=True)
class Block:
    start: int
    stop: int
    has_indel: bool


def call_rows(path, sample, chrom, begin, end):
    with pysam.VariantFile(path) as f:
        if list(f.header.samples) != [sample]:
            raise ValueError(f'Unexpected sample in {path.name}')
        rows = [r for r in f.fetch(chrom, begin, end) if begin <= r.start < end and pass_variant(r)]
        return rows, f.header.copy()


def called(row):
    return {row.alleles[i] for i in row.samples[0]['GT'] if i}


def gq(row):
    value = row.samples[0].get('GQ')
    return 0 if value is None else int(value)


def footprint(row, reference):
    sequence = called(row)
    if (len(row.ref) > 135 or any(len(a) > 150 or not set(a) <= DNA for a in sequence)
            or reference[row.start:row.stop] != row.ref):
        return row.start, row.stop, False
    indel = any(0 < abs(len(a) - len(row.ref)) <= 50 for a in sequence)
    start, stop = row.start, row.stop
    if indel:
        for a in sequence:
            key = small_key(row.start, row.ref, a, reference)
            if key is not None and len(a) != len(row.ref):
                lo, hi = reference_span(key, reference)
                start, stop = min(start, lo), max(stop, hi)
    return start, stop, indel


def signature(row):
    return row.start, row.ref, tuple(sorted(row.alleles[g] for g in row.samples[0]['GT']))


def make_blocks(reference, begin, end, base, split, aux, gaps):
    base_snps = {signature(row) for row in base if all(len(a) == 1 for a in (row.ref, *called(row)))}
    source = [(*footprint(row, reference), False) for row in (*base, *split)]
    source += [(*footprint(row, reference),
                all(len(a) == 1 for a in (row.ref, *called(row))) and signature(row) not in base_snps)
               for row in aux]
    for key in gaps:
        lo, hi = reference_span(key, reference)
        source.append((min(lo, key[0]), max(hi, key[0] + len(key[1])), True, False))
    merged = []
    for start, stop, indel, snp in sorted(source):
        if merged and start < merged[-1][1] + (2 if indel or merged[-1][2] else 0):
            a, b, prior, sub = merged[-1]
            merged[-1] = a, max(stop, b), indel or prior, snp or sub
        else:
            merged.append((start, stop, indel, snp))
    return [Block(a, b, has_indel) for a, b, has_indel, snp in merged
            if (has_indel or snp) and begin <= a < b <= end
            and 1 <= b - a <= 125 and a >= 6 and b + 6 <= len(reference)]


def collect_observations(bam, chrom, reference, blocks):
    if not blocks:
        return []
    starts, ends = [block.start for block in blocks], [block.stop for block in blocks]
    evidence = [defaultdict(list) for _ in blocks]
    libraries = {g['ID']: g.get('LB') or g['ID'] for g in bam.header.to_dict().get('RG', [])}
    for read in bam.fetch(chrom, starts[0] - 6, ends[-1] + 6):
        if not supports_read(read, 20) or read.reference_end is None:
            continue
        first = bisect_left(ends, read.reference_start)
        last = bisect_right(starts, read.reference_end)
        if first == last:
            continue
        lib = libraries.get(read.get_tag('RG'), 'unknown') if read.has_tag('RG') else 'unknown'
        fragment = lib, read.query_name
        for i in range(first, last):
            block = blocks[i]
            evidence_group = observe(read, block.start, block.stop, reference)
            if evidence_group is not None:
                evidence[i][fragment].append(evidence_group)
    return [[obs for group in block.values() if (obs := deduplicate(group)) is not None]
            for block in evidence]


def mapping(rows):
    starts = [r.start for r in rows]

    def inside(left, right):
        return rows[bisect_left(starts, left):bisect_left(starts, right)]
    return inside


def phase_set(row):
    return row.samples[0].get('PS') if row.samples[0].phased else None


def snps(left, pair, ref, chromosome, projector):
    identities = Counter()
    for alt in pair:
        components = primitives(left, ref, alt, chromosome, projector)
        if components is None:
            return None
        identities.update(k for k in components if len(k[1]) == len(k[2]) == 1)
    return identities


def format_records(pair, block, reference, chrom, header, projector):
    position, stop = block.start, block.stop
    ref = reference[position:stop]
    if pair == (ref, ref):
        return []
    if min(len(hap) for hap in pair) < 1:
        return None
    seq = [ref, *pair]
    while min(map(len, seq)) > 1 and len({s[-1] for s in seq}) == 1:
        seq = [s[:-1] for s in seq]
    while min(map(len, seq)) > 1 and len({s[0] for s in seq}) == 1:
        position += 1
        seq = [s[1:] for s in seq]
    ref, a, b = seq
    parts = reconstruction(position, ref, (a, b), reference, projector)
    rows = []
    if parts is not None and all(block.start <= p and p + len(r) <= block.stop for ((p, r, _), _) in parts):
        for (p, r, alt), gt in parts:
            row = header.new_record(contig=chrom, start=p, alleles=(r, alt))
            row.samples[0]['GT'] = gt
            row.samples[0].phased = True
            row.samples[0]['PS'] = position + 1
            rows.append(row)
    else:
        alleles = (ref, *dict.fromkeys(s for s in (a, b) if s != ref))
        if len(alleles) == 1:
            return None
        row = header.new_record(contig=chrom, start=position, alleles=alleles)
        row.samples[0]['GT'] = (alleles.index(a), alleles.index(b))
        rows.append(row)
    for row in rows:
        row.filter.add('PASS')
        row.info['VD49'] = position + 1
    return rows


def templates(left, reference, current, split, aux, gaps, observations, trial):
    old = {p for p, _ in current}
    known = {h for pair in (*old, *split) for h in pair} | {reference}
    if trial.cigar:
        for key in gaps:
            event = Edit(*key)
            for _, paths in current:
                for path in paths:
                    candidate = render(left, reference, [*path, event])
                    if candidate is not None:
                        known.add(candidate)
    if trial.assembly:
        known |= de_novo(observations, trial.partial)
    if trial.use_gatk:
        known.update(h for pair in aux for h in pair)
    counts = Counter(o.sequence for o in observations if o.direction == 'full')
    population = {s for s in known if s and abs(len(s) - len(reference)) <= 50 and set(s) <= DNA}
    # Always retain existing phase states for the likelihood comparison. Bound only the search for changes.
    selected = set(sorted(population, key=lambda s: (-counts[s], s))[:10]) | {reference}
    candidates = novel_pairs(selected)
    candidates.update(pair for pair in split | (aux if trial.use_gatk else set()) if all(pair))
    return old, candidates


def process_cycle(blocks, obs, base, split, aux, gaps, reference, chrom, header, trial, projector):
    original, split_rows, aux_rows = map(mapping, (base, split, aux))
    gap_map = defaultdict(list)
    starts = [block.start for block in blocks]
    for key in sorted(gaps):
        i = bisect_right(starts, key[0]) - 1
        if i >= 0 and key[0] + len(key[1]) <= blocks[i].stop:
            gap_map[i].append(key)
    global_phase = Counter(ps for row in base if (ps := phase_set(row)) is not None)
    edits, skipped, removed, inserted = [], Counter(), set(), []
    for i, (block, evidence) in enumerate(zip(blocks, obs)):
        begin, end = block.start, block.stop
        rows = original(begin, end)
        local = Counter(ps for row in rows if (ps := phase_set(row)) is not None)
        if any(global_phase[ps] != n for ps, n in local.items()):
            skipped['external_phase_set'] += 1
            continue
        if not block.has_indel and not trial.use_gatk:
            continue
        if sum(o.direction == 'full' for o in evidence) < trial.minimum_depth:
            skipped['insufficient_spanning_fragments'] += 1
            continue
        ref = reference[begin:end]
        current = copies(begin, ref, rows)
        if not current:
            skipped['no_valid_original_phase'] += 1
            continue
        decomposed = {p for p, _ in copies(begin, ref, split_rows(begin, end))}
        assembled = {p for p, _ in copies(begin, ref, aux_rows(begin, end))} if trial.use_gatk else set()
        current_pairs, alternative = templates(begin, ref, current, decomposed, assembled, gap_map[i], evidence, trial)
        signatures = None

        def allowed(pair):
            nonlocal signatures
            # For the earlier trials retain all existing local SNP genotypes.
            if signatures is None:
                signatures = [snps(begin, old, ref, reference, projector)
                              for old in current_pairs | assembled]
            target = snps(begin, pair, ref, reference, projector)
            valid = target is not None and target in signatures
            if not valid:
                skipped['nearby_snp_guard'] += 1
            return valid

        answer = choose(current_pairs, alternative, evidence, trial.partial, trial.margin, trial.minimum_alt,
                        trial.minimum_depth, admissible=allowed)
        if answer is None:
            continue
        gain, pair, voters, depth = answer
        result = format_records(pair, block, reference, chrom, header, projector)
        if result is None or any(row.start < begin or row.stop > end for row in result):
            skipped['format_guard'] += 1
            continue
        removed.update(signature(row) for row in rows)
        inserted.extend(result)
        edits.append({'bounds_bed0': [begin, end], 'old_count': len(rows), 'new_count': len(result),
                      'll_gain': round(gain, 3), 'full_fragments': depth, 'voters': voters,
                      'indel_block': block.has_indel})
    return [row for row in base if signature(row) not in removed] + inserted, edits, skipped


def run(base, split, gatk, bam, fasta, sample, chrom, bounds, destination, rounds):
    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    begin, end = bounds
    with pysam.FastaFile(fasta) as file:
        reference = file.fetch(chrom).upper()
    original, header = call_rows(base, sample, chrom, begin, end)
    decomposed, _ = call_rows(split, sample, chrom, begin, end)
    assembly, _ = call_rows(gatk, sample, chrom, begin, end)
    assembly = [r for r in assembly if (r.qual or 0) >= 30 and gq(r) >= 20]
    with pysam.AlignmentFile(bam, reference_filename=str(fasta)) as reads:
        if reads.get_reference_length(chrom) != len(reference):
            raise ValueError('BAM and FASTA disagree')
        if {g['SM'] for g in reads.header.to_dict()['RG']} != {sample}:
            raise ValueError('BAM and calls have different sample identities')
        gaps = gap_candidates(reads, reference, chrom, begin, end)
        blocks = make_blocks(reference, begin, end, original, decomposed, assembly, gaps)
        obs = collect_observations(reads, chrom, reference, blocks)
    header.info.add('VD49', 1, 'Integer', 'VarDepth 49 locally genotyped block, one-based')
    if 'PS' not in header.formats:
        header.formats.add('PS', 1, 'Integer', 'Phase set')
    with tempfile.TemporaryDirectory(prefix='repeat49-', dir=destination) as work:
        workspace = Path(work)
        projector = private_projector(workspace)
        for number in rounds:
            begin_cycle = time.monotonic()
            rows, edits, skipped = process_cycle(blocks, obs, original, decomposed, assembly, gaps,
                                                  reference, chrom, header, TRIALS[number - 1], projector)
            label = f'cycle{number}'
            temporary = workspace / (label + '.vcf.gz')
            with pysam.VariantFile(temporary, 'wz', header=header) as file:
                for row in sorted(rows, key=lambda r: (r.start, r.alleles)):
                    row.translate(header)
                    file.write(row)
            pysam.tabix_index(str(temporary), preset='vcf')
            report = workspace / (label + '.json')
            row = {'trial': number, 'profile': vars(TRIALS[number - 1]), 'sample': sample,
                   'bounds_bed0': [chrom, begin, end], 'blocks': len(blocks),
                   'skip_counts': dict(skipped), 'edits': edits,
                   'prep_seconds': begin_cycle - started,
                   'apply_seconds': time.monotonic() - begin_cycle, 'sha256': digest(temporary)}
            report.write_text(json.dumps(row, indent=2) + '\n')
            targets = [destination / (label + suffix) for suffix in ('.vcf.gz', '.vcf.gz.tbi', '.json')]
            linked = []
            try:
                for f, target in zip((temporary, Path(str(temporary) + '.tbi'), report), targets):
                    os.link(f, target)
                    linked.append((f, target))
            except OSError:
                for temp, target in reversed(linked):
                    if target.exists() and os.path.samefile(temp, target):
                        target.unlink()
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'split', 'gatk', 'bam', 'reference', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--chrom', required=True)
    parser.add_argument('--bounds', required=True, type=int, nargs=2)
    parser.add_argument('--rounds', required=True, type=int, nargs='+', choices=range(1, 6))
    a = parser.parse_args()
    run(a.base, a.split, a.gatk, a.bam, a.reference, a.sample, a.chrom, a.bounds, a.out, a.rounds)
