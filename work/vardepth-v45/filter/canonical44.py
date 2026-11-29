"""Single-sample scoring view used by the v44 benchmark and filter.

Keep original records for delivery. Remove incomplete/reference genotypes from
scoring and discard unused ALTs for features, using bcftools' own A/R/G remap.
Only records which need allele trimming pass through a temporary BCF.
"""
import collections
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pysam
import pysam.bcftools


def retained_indices(record, sample):
    gt = record.samples[sample].get('GT')
    if not gt or len(gt) != 2 or None in gt or gt == (0, 0):
        return ()
    if min(gt) < 0 or max(gt) >= len(record.alleles):
        raise ValueError(f'Invalid GT at {record.chrom}:{record.pos}')
    return tuple(sorted({0, *gt}))


def collect_profile(source, sample, width, stage_trim=None):
    """Match the unique first biallelic SNV anchor in each position of query.vcf."""
    hist = collections.defaultdict(collections.Counter)
    last = None
    for record in source:
        kept = retained_indices(record, sample)
        if not kept:
            continue
        alleles = record.alleles
        if len(kept) != len(alleles) and stage_trim is not None:
            stage_trim(record)
        if len(kept) != 2 or any(alleles[i] not in ('A', 'C', 'G', 'T') for i in kept):
            continue
        position = record.chrom, record.start
        if position == last:
            continue
        last = position
        dp = record.samples[sample].get('DP')
        if dp is not None and dp >= 0:
            hist[record.chrom, record.start // width][min(dp, 10000)] += 1
    median = {}
    for window, counts in hist.items():
        n = sum(counts.values())
        if n < 20:
            continue
        cumulative = 0
        for depth in sorted(counts):
            cumulative += counts[depth]
            if cumulative >= (n + 1) // 2:
                median[window] = float(depth)
                break
    return median


def paired_views(source, sample, trimmed):
    for record in source:
        kept = retained_indices(record, sample)
        if not kept:
            yield record, None
        elif len(kept) == len(record.alleles):
            yield record, record
        else:
            view = next(trimmed, None)
            expected_gt = tuple(kept.index(i) for i in record.samples[sample]['GT'])
            if (view is None or (view.chrom, view.start, view.id) !=
                    (record.chrom, record.start, record.id) or
                    view.alleles != tuple(record.alleles[i] for i in kept) or
                    view.samples[sample]['GT'] != expected_gt):
                raise ValueError('Canonical allele projection and original VCF are out of sync')
            yield record, view
    if next(trimmed, None) is not None:
        raise ValueError('Trailing records in canonical allele projection')


@contextmanager
def scoring_input(path, width, directory):
    directory = Path(directory)
    staged = directory / 'unused-alt.bcf'
    with pysam.VariantFile(path) as source, ExitStack() as stack:
        if len(source.header.samples) != 1:
            raise ValueError('Exactly one sample required')
        sample = list(source.header.samples)[0]
        writer = None

        def stage(record):
            nonlocal writer
            if writer is None:
                writer = stack.enter_context(pysam.VariantFile(staged, 'wb0', header=source.header))
            writer.write(record)

        median = collect_profile(source, sample, width, stage)
    with pysam.VariantFile(path) as source, ExitStack() as stack:
        trimmed = iter(())
        if staged.exists():
            dest = directory / 'trimmed.bcf'
            pysam.bcftools.view('-a', '--no-version', '-Ou', '-o', str(dest), str(staged),
                                catch_stdout=False)
            # An unindexed sequential BCF stream is sufficient for this sparse join.
            stream = stack.enter_context(dest.open('rb'))
            trimmed = stack.enter_context(pysam.VariantFile(stream))
        yield sample, source.header, median, paired_views(source, sample, trimmed)
