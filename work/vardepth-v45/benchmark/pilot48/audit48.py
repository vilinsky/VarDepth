"""Describe residual SNP and short-indel errors after freezing the HG001 policy."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

import pysam

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmark'))
sys.path.insert(0, str(ROOT / 'caller'))
import compact45
from compact45 import call_class, intervals
from indel_errors45 import bin_indel
from reconcile47 import read_table, small_key
from anchored48 import Support


def single_allele(row, reference):
    genotype = row.samples[0]['GT']
    called = set(genotype) - {0}
    if len(called) != 1:
        return None
    allele = called.pop()
    key = small_key(row.start, row.ref, row.alleles[allele], reference)
    return (key, genotype.count(allele)) if key else None


def errors(study, mode, method, scope, kind, metric, reference):
    path = study / 'errors' / f'{mode}-{method}' / scope / f'{metric}.vcf.gz'
    output, complex_count = set(), 0
    with pysam.VariantFile(path) as vcf:
        for row in vcf:
            category = call_class(row)
            if category != kind or (kind == 'INDEL' and bin_indel(row) == '>50'):
                continue
            event = single_allele(row, reference)
            if event:
                output.add(event)
            else:
                complex_count += 1
    return output, complex_count


def snps(study, mode, scope, split, reference):
    final, complex_count = errors(study, mode, 'v48', scope, 'SNP', 'fn', reference)
    other, _ = errors(study, mode, 'quilt2', scope, 'SNP', 'fn', reference)
    _, rows, _ = read_table(split / 'tables' / (mode + '.npz'))
    rows = {tuple(r[:3]): r[4:6] for r in rows if len(r[1]) == len(r[2]) == 1}
    with pysam.VariantFile(study / 'data/panel.bcf') as panel:
        sites = {(row.start, row.ref, row.alts[0]) for row in panel
                 if len(row.ref) == len(row.alts[0]) == 1}
    classes = Counter()
    examples = []
    for key, dosage in sorted(final - other):
        if key not in sites:
            label = 'outside_panel'
        elif key not in rows:
            label = 'not_proposed'
        else:
            ref, alt = rows[key]
            label = 'no_alt_fragment' if alt == 0 else 'alt_fragment_seen'
        classes[label] += 1
        if len(examples) < 6:
            examples.append({'chrom': 'chr22', 'position1': key[0] + 1, 'ref': key[1], 'alt': key[2],
                             'truth_alt_dosage': dosage, 'kind': label, 'observations': rows.get(key)})
    return {'v48_fn_single_allele': len(final), 'v48_fn_complex': complex_count,
            'v48_fn_seen_as_correct_by_QUILT2': len(final - other), 'classes': dict(classes), 'examples': examples}


def indels(root, study, split, reference):
    # Use RTG's haplotype-matched errors before grouping exact normalized single alleles.
    earlier, _ = errors(study, 'wgs', 'v47', 'all', 'INDEL', 'fp', reference)
    final, _ = errors(study, 'wgs', 'v48', 'all', 'INDEL', 'fp', reference)
    missed, complex_count = errors(study, 'wgs', 'v48', 'all', 'INDEL', 'fn', reference)
    track = intervals(root / 'package/GRCh38_AllTandemRepeats.bed.gz')
    starts = [left for left, _ in track]
    receipt = json.loads((split / 'anchors/wgs.json').read_bytes())
    support = {(p, ref, alt): Support(*fields) for p, ref, alt, *fields in receipt['support']}
    removed = []
    for key, dose in sorted(earlier - final):
        index = bisect_right(starts, key[0]) - 1
        if index >= 0 and key[0] < track[index][1]:
            votes = support.get(key)
            removed.append({'position1': key[0] + 1, 'ref': key[1], 'alt': key[2],
                            'previous_alt_dosage': dose, 'anchored': vars(votes) if votes else None})
    classes = Counter()
    for key, _ in missed:
        votes = support.get(key)
        if votes is None:
            classes['missing_window_or_catalogue'] += 1
        else:
            classes['zero_exact_alt' if votes.alt == 0 else 'at_least_one_exact_alt'] += 1
    return {'v47_repeat_fp_removed_single_allele': removed, 'v48_fn_complex': complex_count,
            'residual_fn_anchor_counts': dict(classes)}


def main(root):
    study = root / 'study/confirm'
    split = root / 'study/split-confirm'
    inputs = json.loads((study / 'data/INPUTS.json').read_bytes())
    compact45.CHROM = inputs['chrom']
    compact45.BEGIN, compact45.END = inputs['holdout_bed0']
    with pysam.FastaFile(study / 'data/chr22.fa') as fa:
        reference = fa.fetch('chr22').upper()
    data = {'lowpass_SNP': snps(study, 'lowpass', 'all', split, reference),
            'hybrid_outside_SNP': snps(study, 'hybrid', 'outside', split, reference),
            'WGS_indel': indels(root, study, split, reference)}
    with (study / 'ERROR_AUDIT.json').open('x') as out:
        json.dump(data, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root.resolve())
