"""Reconcile decomposed diploid alleles using two-flank read and panel evidence."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pysam

from reconcile47 import NAMES, digest, originals, read_table
from anchored48 import Support, collect


@dataclass(frozen=True)
class IndelRule:
    min_depth: int
    drop_fraction: float
    add_fragments: int
    add_fraction: float
    require_both_strands: bool
    protect_panel: float
    dosage_updates: bool


INDEL = {
    'repeat': IndelRule(7, .08, 3, .28, True, .96, False),
    'balanced': IndelRule(6, .12, 3, .22, False, .98, True),
    'sensitive': IndelRule(5, .12, 2, .22, False, .98, False),
}
SNP = {'strict': (.985, .98, .96), 'balanced': (.943, .955, .92), 'sensitive': (.90, .92, .89)}
GP_COLUMNS = [NAMES.index(name + '.posterior') for name in ('glimpse', 'glimpse-flat')]
TARGET = NAMES.index('target')
PILEUP = [NAMES.index(name + '.same_dosage') for name in ('pileup', 'pileup2', 'freebayes')]


def posterior(features):
    values = np.asarray(features[:, GP_COLUMNS], dtype=np.float64).T
    if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
            or np.any(values.sum(axis=1) > 1.00001)):
        return None
    return np.column_stack((1 - values.sum(axis=1), values)).clip(0, 1)


def snp_genotype(old, refs, alts, features, profile):
    """Use concordant conditional genotypes, with direct-read vetoes at the site."""
    gp = posterior(features)
    if gp is None:
        return old, 0.
    call = gp.argmax(axis=1)
    if call[0] != call[1]:
        return old, 0.
    dose = int(call[0])
    confidence = float(gp[:, dose].min())
    add, keep_ref, change = SNP[profile]
    if dose == old or confidence < (change if old and dose else keep_ref if old else add):
        return old, confidence
    if not dose:
        return (0 if alts == 0 else old), confidence
    if refs >= 4 and not alts:
        return old, confidence
    if dose == 2 and refs >= 2:
        return old, confidence
    if old == 2 and dose == 1 and alts >= 6 and refs == 0:
        return old, confidence
    return dose, confidence


def indel_genotype(old, support, features, profile):
    """Respect sparse read support and downgrade lengths contradicted by spanning fragments."""
    rule = INDEL[profile]
    gp = posterior(features)
    best = 0.
    if gp is not None:
        best = float(gp[:, 1:].sum(axis=1).min())
    if old:
        contradictory = (support.shifts >= 2 and support.depth >= rule.min_depth
                         and support.fraction <= rule.drop_fraction
                         and support.ref + support.other >= rule.min_depth)
        if contradictory and best < rule.protect_panel:
            return 0, 1 - support.fraction
        if rule.dosage_updates and support.alt_starts >= 3:
            if old == 2 and support.ref >= 3 and support.ref / support.depth >= .23:
                return 1, support.fraction
            if old == 1 and support.alt >= 10 and support.ref == 0 and support.other <= 1:
                if gp is None or gp[:, 2].max() >= .65 or np.any(features[1, PILEUP] == 1):
                    return 2, support.fraction
        return old, support.fraction
    if (support.alt < rule.add_fragments or support.fraction < rule.add_fraction
            or support.alt_starts < 2 or (rule.require_both_strands and support.alt_orientations < 2)):
        return 0, support.fraction
    read_call = np.any(features[:, PILEUP] == 1)
    # Rescues supported only by the CIGAR catalogue need more distinct fragments.
    if not read_call and best < .9 and (support.alt < 4 or support.alt_starts < 3):
        return 0, support.fraction
    alt2 = gp is not None and gp[:, 2].min() >= .95
    read_alt2 = np.any(features[1, PILEUP] == 1)
    homozygous = support.ref == 0 and support.other == 0 and (
        support.alt >= 9 or support.alt >= 4 and (alt2 or read_alt2))
    return (2 if homozygous else 1), support.fraction


def load_evidence(table, bam, reference, output):
    start = time.monotonic()
    _, catalog, meta = read_table(table)
    if digest(bam) != meta['bam_sha256'] or digest(reference) != meta['reference_sha256']:
        raise ValueError('Evidence input differs from the decomposed feature table')
    chrom, _, _ = meta['region0']
    keys = [tuple(row[:3]) for row in catalog if len(row[1]) != len(row[2])]
    with pysam.FastaFile(reference) as fasta, pysam.AlignmentFile(bam, reference_filename=str(reference)) as reads:
        stats = collect(reads, chrom, fasta.fetch(chrom).upper(), keys)
    payload = {'table_sha256': digest(table), 'wall_seconds': time.monotonic() - start,
               'support': [[*key, *vars(count).values()] for key, count in sorted(stats.items())]}
    with tempfile.NamedTemporaryFile(dir=output.parent, mode='w', prefix='.anchor-') as temp:
        json.dump(payload, temp, separators=(',', ':'))
        temp.write('\n')
        temp.flush()
        os.link(temp.name, output)


def proposed(current, matrix, catalog, anchors, profile, assay):
    for i, (pos, ref, alt, _, refs, alts, _) in enumerate(catalog):
        key = pos, ref, alt
        previous = current.get(key, (0, None))[0]
        features = matrix[2 * i:2 * i + 2]
        category = 'snp' if len(ref) == len(alt) else 'indel'
        setting = profile[category]
        if setting == 'off':
            continue
        if category == 'snp':
            if assay in ('wes', 'hybrid') and features[0, TARGET]:
                continue
            dose, confidence = snp_genotype(previous, refs, alts, features, setting)
        else:
            evidence = anchors.get(key)
            if evidence is None:
                continue
            if assay == 'hybrid' and features[0, TARGET] and evidence.depth < 10:
                continue
            dose, confidence = indel_genotype(previous, evidence, features, setting)
            refs, alts = evidence.ref, evidence.alt
        if dose != previous:
            yield key, previous, dose, confidence, refs, alts


def call_record(header, chrom, key, before, after, ref_count, alt_count):
    pos, ref, alt = key
    row = header.new_record(contig=chrom, start=pos, alleles=(ref, alt))
    row.filter.add('PASS')
    row.info['V48Action'] = 'genotype' if before else 'rescue'
    call = row.samples[0]
    call['GT'] = (0, 1) if after == 1 else (1, 1)
    if 'AD' in header.formats:
        call['AD'] = (ref_count, alt_count)
    if 'DP' in header.formats:
        call['DP'] = ref_count + alt_count
    return row


def adjusted(source, chrom, reference, left, right, sample, matrix, catalog, anchors, profile, assay, temp):
    header, current, immutable = originals(source, sample, reference, chrom, left, right)
    header.info.add('V48Action', 1, 'String', 'Coverage-adaptive anchored reconciliation action')
    changes, counts = [], Counter()
    for key, old, new, confidence, refs, alts in proposed(current, matrix, catalog, anchors, profile, assay):
        if old and not new:
            del current[key]
            counts['removed'] += 1
        else:
            changes.append((confidence, key, old, new, refs, alts))
    occupied = np.zeros(right - left + 512, dtype=np.bool_)
    for row in immutable + [row for _, row in current.values()]:
        occupied[max(0, row.start - left):row.stop - left] = True
    novel = []
    for _, key, old, new, refs, alts in sorted(changes, key=lambda item: (-item[0], item[1])):
        pos, ref, _ = key
        chosen = slice(pos - left, pos - left + len(ref))
        if old:
            # Keep shifted genotype replacements at the exact existing representation.
            original = current[key][1]
            alt_index = next(a for a in original.samples[0]['GT'] if a)
            replacement = (original.start, original.ref, original.alleles[alt_index])
            current[key] = (new, call_record(header, chrom, replacement, old, new, refs, alts))
        elif occupied[chosen].any():
            counts['overlap_veto'] += 1
            continue
        else:
            novel.append(call_record(header, chrom, key, old, new, refs, alts))
            occupied[chosen] = True
        counts['genotypes_changed' if old else 'rescued'] += 1
    rows = immutable + [row for _, row in current.values()] + novel
    with pysam.VariantFile(temp, 'wz', header=header) as output:
        for row in sorted(rows, key=lambda row: (row.start, row.alleles)):
            row.translate(header)
            output.write(row)
    pysam.tabix_index(str(temp), preset='vcf')
    return dict(counts)


def apply(table, evidence, source, reference, policy, output):
    start = time.monotonic()
    matrix, catalog, meta = read_table(table)
    counts = json.loads(evidence.read_bytes())
    if counts['table_sha256'] != digest(table) or meta['reference_sha256'] != digest(reference):
        raise ValueError('Evidence receipt and reference differ from the feature table')
    assay = meta['assay']
    profile = json.loads(policy.read_bytes())[assay]
    if profile['snp'] not in (*SNP, 'off') or profile['indel'] not in (*INDEL, 'off'):
        raise ValueError('Unknown assay policy')
    paths = output, Path(str(output) + '.tbi'), Path(str(output) + '.json')
    if any(path.exists() for path in paths):
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        vcf = Path(tmp) / 'calls.vcf.gz'
        if profile['indel'] == profile['snp'] == 'off':
            shutil.copyfile(source, vcf)
            shutil.copyfile(str(source) + '.tbi', str(vcf) + '.tbi')
            changes = {}
        else:
            anchors = {(p, r, a): Support(*fields) for p, r, a, *fields in counts['support']}
            chrom, left, right = meta['region0']
            with pysam.FastaFile(reference) as fa:
                sequence = fa.fetch(chrom).upper()
            changes = adjusted(source, chrom, sequence, left, right, meta['sample'], matrix, catalog,
                               anchors, profile, assay, vcf)
        receipt = vcf.with_suffix('.json')
        result = {'assay': assay, 'region0': meta['region0'], 'profile': profile, 'changes': changes,
                  'source_sha256': digest(source), 'output_sha256': digest(vcf), 'policy_sha256': digest(policy),
                  'wall_seconds': time.monotonic() - start}
        receipt.write_text(json.dumps(result, indent=2) + '\n')
        linked = []
        try:
            for temporary, destination in zip((vcf, Path(str(vcf) + '.tbi'), receipt), paths):
                os.link(temporary, destination)
                linked.append((temporary, destination))
        except OSError:
            for temporary, destination in reversed(linked):
                if destination.exists() and os.path.samefile(temporary, destination):
                    destination.unlink()
            raise
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name, fields in (('prepare', ('table', 'bam', 'reference', 'out')),
                         ('apply', ('table', 'evidence', 'source', 'reference', 'policy', 'out'))):
        command = sub.add_parser(name)
        for arg in fields:
            command.add_argument('--' + arg, type=Path, required=True)
    a = p.parse_args()
    if a.command == 'prepare':
        load_evidence(a.table, a.bam, a.reference, a.out)
    else:
        print(json.dumps(apply(a.table, a.evidence, a.source, a.reference, a.policy, a.out)))


if __name__ == '__main__':
    main()
