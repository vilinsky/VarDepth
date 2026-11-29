"""Apply v44 on the benchmark scoring representation and emit original alleles."""
import argparse
import collections
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pysam

from canonical44 import scoring_input
from features43 import NAMES, features, key_and_kind
from policy44 import decisions


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def invariant(record):
    info = {k: record.info[k] for k in record.info if k != 'V44OF'}
    calls = {s: {k: v for k, v in c.items() if k != 'V44P'}
             for s, c in record.samples.items()}
    phase = {s: c.phased for s, c in record.samples.items()}
    data = [record.chrom, record.start, record.id, record.alleles, record.qual,
            info, calls, phase]
    return json.dumps(data, sort_keys=True, separators=(',', ':')).encode() + b'\n'


def annotate_header(header, model_digest, refinement):
    header = header.copy()
    if 'V44OF' in header.info or 'V44P' in header.formats:
        raise ValueError('Input already processed with v44')
    header.info.add('V44OF', 1, 'String', 'Original filter before learned coverage-aware acceptance')
    header.formats.add('V44P', 1, 'Float',
                       'Experimental v44 correctness score; missing if scoring skipped; not GP')
    header.filters.add('V44LowConfidence', None, None, 'Below learned acceptance threshold')
    header.add_meta('VarDepth_filter_model_sha256', value=model_digest)
    header.add_meta('VarDepth_scoring_view', value='complete diploid nonref; unused ALT trimmed for scoring only')
    header.add_meta('VarDepth_filter_development_sample', value='HG005;independent_validation_not_established')
    if refinement is not None:
        header.add_meta('VarDepth_indel_policy', value=refinement['name'])
        header.add_meta('VarDepth_indel_evidence', value=indel_evidence(refinement))
    return header


def indel_evidence(refinement):
    if refinement['version'] == 1:
        return 'called_alleles_only'
    if refinement['version'] == 2:
        return 'original_allele_catalog'
    raise ValueError('Unsupported indel evidence schema')


def score_batch(pending, model, counts, sparse_policy=None):
    results = {}
    for kind, name in [(0, 'SNV'), (1, 'INDEL')]:
        indices = [i for i, row in enumerate(pending) if row[1] == kind]
        if not indices:
            continue
        x = np.asarray([pending[i][2] for i in indices], dtype=np.float32)
        base_model = model['classes'][name]
        passed, probability, _ = decisions(base_model, x, model['coverage_bins'])
        if kind == 1 and model.get('indel_refinement') is not None:
            from indel45 import decide
            selected = [j for j, i in enumerate(indices) if pending[i][3] is not None]
            updated = passed.copy()
            if selected:
                subset = slice(None) if len(selected) == len(indices) else selected
                auxiliary = np.asarray([pending[indices[j]][3] for j in selected], dtype=np.float32)
                refined = np.asarray(decide(model['indel_refinement'], auxiliary, x[subset], passed[subset],
                                            probability[subset], base_model=base_model), dtype=bool)
                if refined.shape != (len(selected),):
                    raise ValueError('Wrong number of indel refinement decisions')
                updated[subset] = refined
            counts['indel_promoted_vs_v44'] += int(np.sum(updated & ~passed))
            counts['indel_demoted_vs_v44'] += int(np.sum(~updated & passed))
            passed = updated
        if kind == 1 and sparse_policy is not None and sparse_policy.active:
            selected = [j for j, i in enumerate(indices) if pending[i][6] is not None]
            if selected:
                extra = [pending[indices[j]][6] for j in selected]
                updated = sparse_policy.decide(x[selected], extra)
                counts['sparse_indels_scored'] += len(selected)
                counts['sparse_promoted_vs_v45'] += int(np.sum(updated & ~passed[selected]))
                counts['sparse_demoted_vs_v45'] += int(np.sum(~updated & passed[selected]))
                passed[selected] = updated
        counts['scored'] += int(np.isfinite(probability).sum())
        counts['unconditional_acceptance_score_skipped'] += int(np.isnan(probability).sum())
        results.update((i, (float(p), bool(keep))) for i, p, keep in zip(indices, probability, passed))
    return results


def write_batch(pending, model, sample, writer, counts, before, after, sparse_policy=None, record_audit=None):
    audit = invariant if record_audit is None else record_audit
    scored = score_batch(pending, model, counts, sparse_policy)
    for i, row in enumerate(pending):
        record, kind, _, _, original, inherit = row[:6]
        before.update(audit(record))
        record.translate(writer.header)
        if i in scored:
            probability, passed = scored[i]
            record.info['V44OF'] = original or '.'
            record.samples[sample]['V44P'] = probability if math.isfinite(probability) else None
            record.filter.clear()
            record.filter.add('PASS' if passed else 'V44LowConfidence')
            name = 'SNV' if kind == 0 else 'INDEL'
            counts[name + ('_accepted' if passed else '_rejected')] += 1
            was_passing = original in ('PASS', '.', '')
            counts['promoted'] += passed and not was_passing
            counts['demoted'] += not passed and was_passing
        elif inherit:
            record.info['V44OF'] = original
            record.filter.clear()
            record.filter.add('PASS')
            counts['unmodelled_inherit_sensitivity'] += 1
        else:
            counts['unchanged_unsupported_or_hard_filter'] += 1
        after.update(audit(record))
        writer.write(record)
    counts['records'] += len(pending)
    pending.clear()


def apply(source, target, model_path, indel_regions=None, *, sparse_policy=None, record_audit=None):
    start = time.monotonic()
    cpu = time.process_time()
    source, target = Path(source), Path(target)
    index = Path(str(target) + '.tbi')
    receipt_path = Path(str(target) + '.filter.json')
    for path in (target, index, receipt_path):
        if path.exists():
            raise FileExistsError(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model = json.loads(Path(model_path).read_text())
    if model['feature_names'] != NAMES:
        raise ValueError('Feature schema mismatch')
    model_digest = sha(model_path)
    width = model['context_window_bp']
    refinement = model.get('indel_refinement')
    scope = None
    if indel_regions is not None:
        from regions45 import IndelRegions, RULE
        if refinement is None:
            raise ValueError('--indel-regions requires a model with an indel refinement')
        scope = IndelRegions(indel_regions)
    extract_indel = None
    if refinement is not None:
        from indel45 import extract as extract_indel
    counts = collections.Counter()
    before, after = hashlib.sha256(), hashlib.sha256()
    soft = {'PASS', '.', '', 'LowQual'}

    with tempfile.TemporaryDirectory(prefix='.vardepth-filter-', dir=target.parent) as scratch:
        directory = Path(scratch)
        staged = directory / 'calls.vcf.gz'
        with scoring_input(source, width, directory) as (sample, header, median, rows):
            out_header = annotate_header(header, model_digest, refinement)
            if sparse_policy is not None:
                out_header.add_meta('VarDepth_sparse_indel_model_sha256', value=sparse_policy.sha256)
                out_header.add_meta('VarDepth_sparse_indel_assay', value=sparse_policy.assay)
            if scope is not None:
                scope.validate(header)
                out_header.add_meta('VarDepth_indel_regions_sha256', value=scope.sha256)
                out_header.add_meta('VarDepth_indel_region_rule', value=RULE)
            with pysam.VariantFile(staged, 'wz', header=out_header) as writer:
                pending = []
                for record, view in rows:
                    current = set(record.filter)
                    original = (record.info.get('V42OF') if 'V42OF' in header.info else None)
                    if isinstance(original, tuple):
                        original = ';'.join(original)
                    original = original or ';'.join(record.filter)
                    eligible = view is not None and (current | set(original.split(';'))).issubset(soft)
                    kind = key_and_kind(view, sample)[1] if eligible else None
                    x = aux = sparse = None
                    if kind is not None:
                        context = median.get((record.chrom, record.start // width), float('nan'))
                        x = features(view, sample, context)
                        if kind == 1 and extract_indel is not None:
                            inside = scope is None or scope.contains(record.chrom, record.start)
                            if scope is not None:
                                counts['indel_inside_regions' if inside else 'indel_outside_regions'] += 1
                            if inside:
                                evidence = record if refinement['version'] == 2 else view
                                aux = extract_indel(evidence, sample)
                    if kind == 1 and sparse_policy is not None and sparse_policy.active:
                        if scope is None or not scope.contains(record.chrom, record.start):
                            from sparse46 import supplementary
                            sparse = supplementary(view, sample)
                    inherit = eligible and kind is None and original == 'LowQual'
                    pending.append((record, kind, x, aux, original, inherit, sparse))
                    if len(pending) == 4096:
                        write_batch(pending, model, sample, writer, counts, before, after, sparse_policy, record_audit)
                write_batch(pending, model, sample, writer, counts, before, after, sparse_policy, record_audit)
        if before.digest() != after.digest():
            raise ValueError('Genotype, original quality or phase changed')
        pysam.tabix_index(str(staged), preset='vcf', force=False)
        receipt = dict(success=True, version='0.45.0-dev1', counts=dict(counts),
                       source_sha256=sha(source), output_sha256=sha(staged), model_sha256=model_digest,
                       scoring_view='complete_diploid_nonref_trim_unused_alt',
                       indel_policy=refinement['name'] if refinement is not None else None,
                       indel_evidence=indel_evidence(refinement) if refinement is not None else None,
                       invariant_sha256=before.hexdigest(), genotype_quality_phase_preserved=True,
                       wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
                       truth_used=False)
        if scope is not None:
            receipt['indel_regions'] = {'sha256': scope.sha256, 'rule': RULE}
        if sparse_policy is not None:
            receipt.update(version='0.46.0-dev1', sparse_policy_sha256=sparse_policy.sha256,
                           sparse_assay=sparse_policy.assay, sparse_policy_active=sparse_policy.active)
        staged_receipt = directory / 'receipt.json'
        staged_receipt.write_text(json.dumps(receipt, indent=2) + '\n')
        # Claim the output name exclusively. The receipt is the final completion marker.
        published = []
        try:
            for local, dest in [(staged, target), (Path(str(staged) + '.tbi'), index),
                                (staged_receipt, receipt_path)]:
                os.link(local, dest)
                published.append((local, dest))
        except OSError:
            for local, dest in reversed(published):
                if dest.exists() and os.path.samefile(local, dest):
                    dest.unlink()
            raise
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['source', 'output', 'model']:
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--indel-regions', help='Apply optional indel refinement only at anchors inside this BED[.gz]')
    args = parser.parse_args()
    print(json.dumps(apply(args.source, args.output, args.model, args.indel_regions)))


if __name__ == '__main__':
    main()
