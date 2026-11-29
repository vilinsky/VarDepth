"""Conservative high-depth SNP and indel correction on exactly split variants."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pysam

from reconcile47 import NAMES, digest, originals, read_table, write
from anchored48 import Support


@dataclass(frozen=True)
class Settings:
    filter_repeats: bool
    rescue_indels: bool
    repeat_rescue: bool
    reconcile_snps: bool
    revise_dosage: bool
    indel_votes: int = 2


PROFILES = {
    'filter': Settings(True, False, False, False, False),
    'indels': Settings(True, True, False, False, True),
    'both': Settings(True, True, False, True, True),
    'repeat-strong': Settings(True, True, True, True, True),
    'single-read-caller': Settings(True, True, False, False, True, 1),
}
PILEUP = [NAMES.index(source + '.same_dosage') for source in ('pileup', 'pileup2')]
FREEBAYES = NAMES.index('freebayes.same_dosage')


def read_votes(features):
    # The two BCFtools modes share an engine and contribute one vote between them.
    return (np.any(features[:, PILEUP] == 1., axis=1).astype(int) +
            (features[:, FREEBAYES] == 1.).astype(int))


def supported_dosage(refs, alts, min_alt, min_total):
    depth = refs + alts
    if alts < min_alt or depth < min_total:
        return 0
    fraction = alts / depth
    if .22 <= fraction <= .83 and refs >= 2:
        return 1
    if refs <= 1 and alts >= 10 and fraction >= .91:
        return 2
    return 0


def indel_vote(old, support, votes, profile):
    repeat = support.shifts >= 2
    if old and repeat and profile.filter_repeats:
        strong_contradiction = (support.depth >= 10 and support.alt <= 1 and support.fraction <= .08
                                and support.ref >= 6 and votes[old - 1] == 0)
        if strong_contradiction:
            return 0
    if (old and not profile.revise_dosage) or (not old and not profile.rescue_indels):
        return old
    if repeat and not old and not profile.repeat_rescue:
        return 0
    fragments = 5 if repeat else 3
    dose = supported_dosage(support.ref, support.alt, fragments, 8)
    if (dose == 0 or votes[dose - 1] < profile.indel_votes or support.alt_starts < fragments
            or support.alt_orientations < 2 or support.other > max(2, support.alt // 4)):
        return old
    return dose


def snp_vote(old, ref, alt, votes, profile):
    if not profile.reconcile_snps:
        return old
    if old and ref >= 14 and alt == 0 and votes[old - 1] == 0:
        return 0
    dose = supported_dosage(ref, alt, 4, 9)
    return dose if dose and votes[dose - 1] == 2 else old


def select(matrix, catalog, anchors, current, profile):
    keep = {key: alt for key, (alt, _) in current.items()}
    add, changes = [], Counter()
    scores = np.zeros((len(catalog), 2), dtype=float)
    for i, (pos, ref, alt, _, refs, alts, _) in enumerate(catalog):
        key = pos, ref, alt
        old = keep.get(key, 0)
        votes = read_votes(matrix[2 * i:2 * i + 2])
        if len(ref) != len(alt):
            if key not in anchors:
                continue
            row = anchors[key]
            dose = indel_vote(old, row, votes, profile)
            support = row.ref, row.alt
            category = 'indel'
        else:
            dose = snp_vote(old, refs, alts, votes, profile)
            support = refs, alts
            category = 'snp'
        if dose == old:
            continue
        count = sum(support)
        if dose:
            strength = min(count, 60) / 180 + votes[dose - 1] / 3
            scores[i, dose - 1] = strength
            if old:
                keep[key] = dose
                changes[f'dosage_{category}'] += 1
            else:
                add.append((strength, dose, key, *support))
        else:
            del keep[key]
            changes[f'filtered_{category}'] += 1
    return keep, add, scores, changes


def apply(source, reference, table, evidence, settings, output):
    begin = time.monotonic()
    matrix, catalog, meta = read_table(table)
    data = json.loads(evidence.read_bytes())
    if (meta['assay'] != 'wgs' or meta['baseline_sha256'] != digest(source)
            or meta['reference_sha256'] != digest(reference) or data['table_sha256'] != digest(table)):
        raise ValueError('A matched high-depth whole-genome decomposition table is required')
    policy = json.loads(settings.read_bytes())
    if policy['profile'] not in PROFILES:
        raise ValueError('Unrecognized high-depth profile')
    profile = PROFILES[policy['profile']]
    chrom, left, right = meta['region0']
    with pysam.FastaFile(reference) as fa:
        seq = fa.fetch(chrom).upper()
    _, current, _ = originals(source, meta['sample'], seq, chrom, left, right)
    anchors = {(p, ref, alt): Support(*fields) for p, ref, alt, *fields in data['support']}
    keep, add, scores, changes = select(matrix, catalog, anchors, current, profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    targets = output, Path(str(output) + '.tbi'), Path(str(output) + '.json')
    if any(p.exists() for p in targets):
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        vcf = Path(tmp) / 'result.vcf.gz'
        count = write(source, seq, vcf, chrom, left, right, meta['sample'], keep,
                      add, scores, catalog, settings, changes)
        receipt = {'sample': meta['sample'], 'region0': meta['region0'], 'profile': policy['profile'],
                   'source_sha256': digest(source), 'policy_sha256': digest(settings),
                   'output_sha256': digest(vcf), 'count': count, 'changes': dict(changes),
                   'wall_seconds': time.monotonic() - begin}
        summary = vcf.with_suffix('.json')
        summary.write_text(json.dumps(receipt, indent=2) + '\n')
        linked = []
        try:
            for temp, dest in zip((vcf, Path(str(vcf) + '.tbi'), summary), targets):
                os.link(temp, dest)
                linked.append((temp, dest))
        except OSError:
            for temp, dest in reversed(linked):
                if dest.exists() and os.path.samefile(temp, dest):
                    dest.unlink()
            raise
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'reference', 'table', 'evidence', 'settings', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(apply(a.source, a.reference, a.table, a.evidence, a.settings, a.out)))
