"""Regional WGS call refinement by diploid normalization and optional assembly reconciliation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import shutil
import tempfile
import time

import pysam

from reconcile47 import digest, pass_variant


def alleles_used(row):
    gt = row.samples[0]['GT']
    ids = [0, *sorted(set(gt) - {0})]
    return ids, tuple(row.alleles[i] for i in ids)


def short_dna(alleles):
    return all(a and len(a) <= 512 and not set(a) - set('ACGT') for a in alleles)


def compact(start, alleles, reference, align):
    """Align all called alleles together, retaining the same two local sequences."""
    if reference[start:start + len(alleles[0])] != alleles[0]:
        raise ValueError(f'VCF/FASTA mismatch at position {start + 1}')
    alleles = list(alleles)
    while min(map(len, alleles)) > 1 and len({a[-1] for a in alleles}) == 1:
        alleles = [a[:-1] for a in alleles]
    if align and len({len(a) for a in alleles}) > 1:
        while start and len({a[-1] for a in alleles}) == 1 and reference[start-1] in 'ACGT':
            prefix = reference[start-1]
            alleles = [prefix + a[:-1] for a in alleles]
            start -= 1
    while min(map(len, alleles)) > 1 and len({a[0] for a in alleles}) == 1:
        alleles = [a[1:] for a in alleles]
        start += 1
    return start, tuple(alleles)


def project(header, row, start, alleles, ids, source):
    """Publish a called genotype; the indexed input preserves full candidate posteriors."""
    s = row.samples[0]
    r = header.new_record(contig=row.chrom, start=start, id=row.id, alleles=alleles)
    r.filter.add('PASS')
    r.qual = row.qual
    dest = r.samples[0]
    dest['GT'] = tuple(ids.index(g) for g in s['GT'])
    native = source == 'VarDepth'
    dest.phased = native and s.phased
    if dest.phased and 'PS' in s and s['PS'] is not None:
        dest['PS'] = s['PS']
    for field in ('DP', 'GQ'):
        if field in s and s[field] is not None:
            dest[field] = s[field]
    if source == 'Strelka2' and 'GQX' in s and s['GQX'] is not None:
        dest['GQ'] = s['GQX']
    for field in ('AD', 'AAD'):
        values = s.get(field) if field in s else None
        if values and len(values) == len(row.alleles) and field in header.formats:
            dest[field] = tuple(values[i] for i in ids)
    if native:
        for field in ('SOURCE', 'VD50'):
            if field in row.info:
                r.info[field] = row.info[field]
    r.info['VD51'] = source
    r.info['VD51POS'] = row.pos
    return r


def compact_row(row, header, seq, bounds, cycle, source='VarDepth'):
    ids, alleles = alleles_used(row)
    if not short_dna(alleles) or not bounds[0] <= row.start < row.stop <= bounds[1]:
        return row
    differences = [abs(len(a) - len(alleles[0])) for a in alleles[1:]]
    if max(differences) > 50 or (not any(differences) and cycle < 4) or (len(ids) > 2 and cycle < 3):
        return row
    start, short = compact(row.start, alleles, seq, align=cycle >= 2)
    if start < bounds[0] or start == row.start and short == alleles:
        return row
    return project(header, row, start, short, ids, source)


def sequence_key(row):
    s = row.samples[0]
    return row.start, row.ref, tuple(sorted(row.alleles[i] for i in s['GT']))


def drop_duplicates(rows, stats):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        _, alleles = alleles_used(row)
        if short_dna(alleles) and 0 < max(abs(len(a)-len(row.ref)) for a in alleles) <= 50:
            groups[sequence_key(row)].append(i)
    drop = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        orientations = defaultdict(set)
        for i in indices:
            row, s = rows[i], rows[i].samples[0]
            if s.phased and s.get('PS') is not None:
                orientations[s['PS']].add(tuple(row.alleles[g] for g in s['GT']))
        if any(len(v) > 1 for v in orientations.values()):
            continue
        def priority(i):
            s = rows[i].samples[0]
            return (s.phased and s.get('PS') is not None, s.get('GQ') or 0, -i)
        best = max(indices, key=priority)
        drop.update(i for i in indices if i != best)
    stats['duplicates_removed'] += len(drop)
    return [r for i, r in enumerate(rows) if i not in drop]


def read_region(path, sample, chrom, bounds):
    with pysam.VariantFile(path) as stream:
        if list(stream.header.samples) != [sample]:
            raise ValueError(f'Sample mismatch in {path}')
        rows = [r for r in stream.fetch(chrom, *bounds) if pass_variant(r)]
        return stream.header.copy(), rows


def assembly_choice(cycle, proposals):
    base, hc, st = proposals
    def credible(p, alt_q, ref_q, depth):
        return bool(p.haps) and p.reliable(alt_q if p.rows else ref_q, depth)
    same = hc.haps == st.haps
    if ((cycle >= 7 or not base.haps) and same and credible(hc, 12, 22, 2)
            and credible(st, 12, 22, 2)):
        return 1
    if cycle < 8:
        return 0
    selected = int(credible(hc, 24, 35, 3))
    if cycle >= 9 and credible(st, 30, 38, 4) and not credible(hc, 18, 25, 2):
        selected = 2
    if cycle == 10 and not same:
        if (hc.rows and not st.rows and credible(st, 0, 42, 0)
                and (hc.alt < 5 or hc.q < 35)):
            selected = 2
        elif credible(hc, 15, 40, 4) and not credible(st, 24, 28, 3):
            selected = 1
    return selected


def reconcile(rows, header, seq, args, stats):
    from assembly50 import clusters, proposal, ref_track
    lo, hi = args.bounds
    extra = [read_region(path, args.sample, args.chrom, (lo, hi))[1] for path in (args.gatk, args.strelka)]
    tracks = [None, *(ref_track(path, args.sample, args.chrom, lo, hi)
                      for path in (args.gatk_reference, args.strelka_reference))]
    remove, replacements = set(), []
    for block, groups in clusters([rows, *extra], seq, lo, hi):
        if not (block.has_indel and lo <= block.start < block.stop <= hi and block.stop-block.start <= 250):
            continue
        if any(not short_dna(alleles_used(r)[1]) or
               any(abs(len(r.alleles[i])-len(r.ref)) > 50 for i in r.samples[0]['GT'])
               for group in groups for r in group):
            continue
        props = [proposal(g, seq, block, t, lo, i == 2) for i, (g, t) in enumerate(zip(groups, tracks))]
        donor = assembly_choice(args.cycle, props)
        if not donor or props[donor].haps == props[0].haps:
            continue
        name = ('VarDepth', 'GATK', 'Strelka2')[donor]
        stats[name + '_blocks'] += 1
        remove.update(id(r) for r in groups[0])
        for row in groups[donor]:
            ids, used = alleles_used(row)
            start, alleles = compact(row.start, used, seq, True)
            if start < lo:
                start, alleles = row.start, used
            replacements.append(project(header, row, start, alleles, ids, name))
    return [r for r in rows if id(r) not in remove] + replacements


def apply(args, dest):
    lo, hi = args.bounds
    header, raw = read_region(args.base, args.sample, args.chrom, (lo, hi))
    if 'VD51' in header.info or 'VD51POS' in header.info:
        raise ValueError('Input already carries a v51 provenance tag')
    for key, label in [('DP','Read depth'), ('GQ','Genotype quality'), ('PS','Phase set')]:
        if key not in header.formats:
            header.formats.add(key, 1, 'Integer', label)
    if 'AD' not in header.formats:
        header.formats.add('AD','R','Integer','Allelic depths for the published alleles')
    header.info.add('VD51', 1, 'String', 'Source of the compact diploid genotype')
    header.info.add('VD51POS', 1, 'Integer', 'Original 1-based source position before normalization')
    header.add_meta('VarDepthIndel51Cycle', value=str(args.cycle))
    with pysam.FastaFile(args.reference) as fa:
        seq = fa.fetch(args.chrom).upper()
    if not 0 <= lo < hi <= len(seq):
        raise ValueError('Window outside the FASTA')
    stats = Counter()
    # Include crossing records as barriers for assembly; write them once with the regional stream.
    rows = [compact_row(r, header, seq, (lo, hi), args.cycle) for r in raw]
    stats['normalized'] = sum(a is not b for a, b in zip(raw, rows))
    if args.cycle >= 5:
        inside = [r for r in rows if lo <= r.start < r.stop <= hi]
        boundary = [r for r in rows if not lo <= r.start < r.stop <= hi]
        rows = drop_duplicates(inside, stats) + boundary
    if args.cycle >= 6:
        if not all((args.gatk, args.gatk_reference, args.strelka, args.strelka_reference)):
            raise ValueError('Assembly reconciliation requires both indexed VCF/gVCF pairs')
        rows = reconcile(rows, header, seq, args, stats)
    order = {chrom:i for i,chrom in enumerate(header.contigs)}
    by_pos = lambda r: (order[r.chrom], r.start)
    ready = iter(sorted(rows, key=by_pos))
    item = next(ready, None)
    output = dest/'calls.vcf.gz'
    with pysam.VariantFile(args.base) as src, pysam.VariantFile(output, 'wz', header=header) as sink:
        def write(row):
            row.translate(header)
            sink.write(row)
        for row in src:
            while item is not None and by_pos(item) <= by_pos(row):
                write(item)
                item = next(ready, None)
            if row.chrom == args.chrom and row.start < hi and row.stop > lo and pass_variant(row):
                continue
            write(row)
        while item is not None:
            write(item)
            item = next(ready, None)
    pysam.tabix_index(str(output), preset='vcf')
    return dict(stats)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp)/'result'
        dest.mkdir()
        if args.assay == 'wgs30':
            if args.reference is None or args.bounds is None:
                raise ValueError('WGS requires a reference and bounds')
            stats = apply(args, dest)
        else:
            with pysam.VariantFile(args.base) as src:
                if list(src.header.samples) != [args.sample] or src.index is None:
                    raise ValueError('Expected an indexed VCF for the requested sample')
            for suffix in ('', '.tbi'):
                shutil.copyfile(str(args.base)+suffix, str(dest/'calls.vcf.gz')+suffix)
            stats = {'route':'unchanged'}
        receipt = dict(cycle=args.cycle, assay=args.assay, sample=args.sample, bounds=args.bounds,
                       changes=stats, wall_seconds=time.monotonic()-start,
                       base_sha256=digest(args.base), output_sha256=digest(dest/'calls.vcf.gz'))
        (dest/'RUN.json').write_text(json.dumps(receipt, indent=2)+'\n')
        dest.rename(args.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ('base','out','reference','gatk','gatk-reference','strelka','strelka-reference'):
        p.add_argument('--'+opt, type=Path, required=opt in ('base','out'))
    p.add_argument('--assay',choices=('wgs30','lowpass','wes','hybrid'),required=True)
    p.add_argument('--sample',required=True)
    p.add_argument('--chrom',default='chr22')
    p.add_argument('--bounds',nargs=2,type=int)
    p.add_argument('--cycle',type=int,choices=range(1,11),required=True)
    run(p.parse_args())
