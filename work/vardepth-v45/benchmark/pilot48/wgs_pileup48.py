"""Quantify which high-depth fallback indels benefit from BCFtools genotype evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pysam

from drive48 import digest, score, write as save
from refine48 import measure, tandem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'caller'))
from reconcile47 import NAMES, originals, read_table, write
from anchored48 import Support

CALLS = [NAMES.index(name + '.same_dosage') for name in ('pileup', 'pileup2')]
QUALITY = [NAMES.index(name + '.gq') for name in ('pileup', 'pileup2')]


def proposal(old, support, features, permissive):
    detected = features[:, CALLS] == 1
    q = np.nan_to_num(features[:, QUALITY], nan=-1.)
    strongest = np.max(np.where(detected, q, -1), axis=1)
    dose = int(strongest.argmax()) + 1
    both_agree = detected[dose - 1].all()
    verified = (strongest[dose - 1] >= 20 and (both_agree or permissive)
                and support.depth >= 6 and support.alt >= 2 and support.fraction >= .15
                and (support.shifts < 2 or support.alt_starts >= 3))
    if verified and (dose == 1 or support.ref <= max(1, support.alt // 12)):
        return dose, (float(strongest[dose - 1]) + 1) / (float(strongest[dose - 1]) + 2)
    if (old and not detected[old - 1].any() and support.depth >= 9
            and support.ref >= 7 and support.alt <= 1 and support.fraction <= .08):
        return 0, 1.
    return old, 0.


def process(root, study, profile, method, policy):
    split = root / 'study' / ('split-' + study.name)
    source = split / 'base/wgs/calls.vcf.gz'
    table = split / 'tables/wgs.npz'
    matrix, catalog, meta = read_table(table)
    anchors = json.loads((split / 'anchors/wgs.json').read_bytes())
    ref = study / 'data/chr22.fa'
    if (anchors['table_sha256'] != digest(table) or digest(source) != meta['baseline_sha256']
            or digest(ref) != meta['reference_sha256'] or meta['assay'] != 'wgs'):
        raise ValueError('Incompatible WGS evidence')
    chrom, left, right = meta['region0']
    with pysam.FastaFile(ref) as fa:
        seq = fa.fetch(chrom).upper()
    _, existing, _ = originals(source, meta['sample'], seq, chrom, left, right)
    keep = {k: v[0] for k, v in existing.items()}
    added, changes = [], Counter()
    scores = np.zeros((len(catalog), 2))
    support = {(p, r, a): Support(*fields) for p, r, a, *fields in anchors['support']}
    for i, (p, r, a, *_counts) in enumerate(catalog):
        key = p, r, a
        if key not in support:
            continue
        old = keep.get(key, 0)
        if old and 'V47Parent' in existing[key][1].info:
            continue
        evidence = support[key]
        dose, confidence = proposal(old, evidence, matrix[2 * i:2 * i + 2], profile == 'permissive')
        if dose == old:
            continue
        if dose:
            scores[i, dose - 1] = confidence
            if old:
                keep[key] = dose
                changes['dosage_indel'] += 1
            else:
                added.append((confidence, dose, key, evidence.ref, evidence.alt))
        else:
            del keep[key]
            changes['filtered_indel'] += 1
    out = study / 'refinement-calls' / (method + '.vcf.gz')
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        write(source, seq, out, chrom, left, right, meta['sample'], keep, added, scores, catalog, policy, changes)
        save(Path(str(out) + '.json'), {'changes': dict(changes), 'profile': profile, 'sha256': digest(out)})
    score(root, root / 'base', study, 'wgs', method, out)
    tandem(root, study, method, out)


def main(root):
    study = root / 'study/development'
    folder = root / 'refinement/pileup'
    folder.mkdir(parents=True, exist_ok=True)
    policy = root / 'refinement/selected.json'
    previous = json.loads(policy.read_bytes())['profile']
    current = measure(study, 'split' if previous == 'split' else 'refine-' + previous)
    results = {}
    for profile in ('concordant', 'permissive'):
        variant = folder / (profile + '.json')
        save(variant, {'profile': profile})
        method = 'refine-pileup-' + profile
        process(root, study, profile, method, variant)
        results[profile] = measure(study, method)
    better = [p for p, row in results.items() if row['snp_f1'] >= current['snp_f1']
              and row['indel_f1'] > current['indel_f1'] and row['repeat_fp'] <= current['repeat_fp']]
    selected = max(better, key=lambda p: results[p]['indel_f1']) if better else None
    save(folder / 'DEVELOPMENT.json', {'previous': current, 'profiles': results, 'selected': selected,
                                      'code_sha256': digest(Path(__file__)), 'HG003_used_for_selection': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    main(p.parse_args().root.resolve())
