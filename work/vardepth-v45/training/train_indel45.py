"""Prepare raw candidates for RTG vcfeval and fit genotype-aware indel acceptance."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import sys

import numpy as np
import pysam
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'filter'))
from canonical44 import scoring_input
from features43 import NAMES as BASE_NAMES, features, key_and_kind
from indel45 import MIN_DEPTH, NAMES, eligible_depth, extract, model_features
from policy44 import decisions


def digest(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


def prepare(source, model, chrom, start, end, directory, evidence_view):
    """Save variant features and a haplotype-comparison query; retain adjacent SNVs."""
    if not 0 <= start < end:
        raise ValueError('Supply a nonempty zero-based half-open interval')
    directory.mkdir(parents=True, exist_ok=False)
    width = model['context_window_bp']
    prefix = f'{digest(source)[:20]}_{chrom}_{start}_{end}'
    head = max(0, (start // width - 1) * width)
    tail = ((end + width - 1) // width + 1) * width
    soft = {'PASS', 'LowQual', '.', ''}
    query = directory / 'query.vcf.gz'
    base, extra, ids = [], [], []
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        subset = Path(scratch) / 'region.bcf'
        with pysam.VariantFile(source) as reader:
            with pysam.VariantFile(subset, 'wb', header=reader.header) as writer:
                for record in reader.fetch(chrom, head, tail):
                    writer.write(record)
        with scoring_input(subset, width, scratch) as (sample, header, median, rows):
            out_header = header.copy()
            for name, cardinality in [('AC', 'A'), ('AN', 1)]:
                if name not in out_header.info:
                    out_header.info.add(name, cardinality, 'Integer', 'Allele count after ALT projection')
            if evidence_view == 'original' and any(
                    'bcftools_viewCommand=view -a ' in str(h) and '/assessment/' in str(h)
                    for h in header.records):
                raise ValueError('Original-allele training requires untrimmed raw inference, before view -a')
            if 'V44P' in header.formats:
                raise ValueError('Supply the raw sensitivity candidate VCF, before v44')
            with pysam.VariantFile(query, 'wz', header=out_header) as writer:
                for i, (rec, view) in enumerate(rows):
                    if view is None:
                        continue
                    previous = dict(rec.info.items()).get('V42OF')
                    if isinstance(previous, tuple):
                        previous = ';'.join(previous)
                    if (set(rec.filter) | set((previous or '').split(';'))) - soft:
                        continue
                    # ID is solely for joining RTG query rows, never an input to the model.
                    identifier = f'vd45_{prefix}_{i}'
                    view.id = identifier
                    view.filter.clear()
                    view.filter.add('PASS')
                    view.translate(writer.header)
                    writer.write(view)
                    if not start <= rec.start < end or key_and_kind(view, sample)[1] != 1:
                        continue
                    context = median.get((chrom, rec.start // width), float('nan'))
                    x = features(view, sample, context)
                    base.append(x)
                    extra.append(extract(rec if evidence_view == "original" else view, sample))
                    ids.append(identifier)
    pysam.tabix_index(str(query), preset='vcf')
    x = np.asarray(base, dtype=np.float32).reshape(-1, len(BASE_NAMES))
    a = np.asarray(extra, dtype=np.float32).reshape(-1, len(NAMES))
    keep = eligible_depth(x, MIN_DEPTH)
    np.savez_compressed(directory / 'features.npz', ids=np.asarray(ids)[keep], base=x[keep],
                        auxiliary=a[keep], chrom=chrom, start=start, end=end, prefix=prefix, evidence_view=evidence_view)
    print(json.dumps({'chr': chrom, 'scope': [start, end], 'emitted_indels': len(x),
                      'eligible_depth': int(keep.sum()), 'query_sha256': digest(query)}))


def labelled(dataset):
    """RTG split outputs describe query records even when truth uses another representation."""
    path = Path(dataset['features'])
    with np.load(path, allow_pickle=False) as stored:
        ids = stored['ids'].tolist()
        base, auxiliary = stored['base'], stored['auxiliary']
        chrom = str(stored['chrom'])
        start, end = int(stored['start']), int(stored['end'])
        prefix = f"vd45_{stored['prefix']}_"
        evidence_view = str(stored['evidence_view']) if 'evidence_view' in stored else 'canonical'
    id_to_row = {key: i for i, key in enumerate(ids)}
    labels = np.full(len(ids), -1, dtype=int)
    if len(id_to_row) != len(ids):
        raise ValueError('Duplicate training row ID')
    for y, name in [(1, 'tp.vcf.gz'), (0, 'fp.vcf.gz')]:
        with pysam.VariantFile(Path(dataset['vcfeval']) / name) as reader:
            for record in reader:
                if record.chrom != chrom or not record.id or not record.id.startswith(prefix):
                    raise ValueError(f'{name} must contain the original tagged query records')
                row = id_to_row.get(record.id)
                if row is not None:
                    if not start <= record.start < end:
                        raise ValueError(f'Label for {record.id} falls outside its feature interval')
                    if labels[row] != -1:
                        raise ValueError(f'Ambiguous or duplicated query row in {name}')
                    labels[row] = y
    keep = labels >= 0
    return base[keep], auxiliary[keep], labels[keep], (chrom, start, end), int(sum(~keep)), evidence_view


def f1(y, predictions):
    tp = np.sum(predictions & (y == 1))
    return float(2 * tp / max(1, predictions.sum() + y.sum()))


def fit(manifest_path, base_path, output):
    model = json.loads(base_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if 'indel_refinement' in model or model['feature_names'] != BASE_NAMES:
        raise ValueError('Expected original v44 with the declared feature order')
    dataset_records = {}
    evidence_views = set()
    for split in ['train', 'calibration']:
        xs, ys, groups, originals = [], [], [], []
        dataset_records[split] = []
        regions = set()
        cases = set()
        for case in manifest[split]:
            b, a, y, region, unmatched, evidence_view = labelled(case)
            evidence_views.add(evidence_view)
            if len(evidence_views) != 1:
                raise ValueError('Training and calibration cannot mix evidence views')
            key = (case['assay'], region)
            if key in cases:
                raise ValueError(f'Duplicate assay and scope in {split}')
            cases.add(key)
            if region[0] not in {f'chr{i}' for i in range(1, 17)}:
                raise ValueError('Development is restricted to chr1–16')
            regions.add(region)
            original, _, _ = decisions(model['classes']['INDEL'], b, model['coverage_bins'])
            xs.append(model_features(a, b))
            ys.append(y)
            groups.extend([case['assay']] * len(y))
            originals.append(original)
            dataset_records[split].append({'assay':case['assay'], 'region':region, 'positive':int(y.sum()),
                'negative':int((y == 0).sum()), 'unassessed':unmatched, 'features_sha256':digest(case['features']),
                'tp_sha256':digest(Path(case['vcfeval']) / 'tp.vcf.gz'),
                'fp_sha256':digest(Path(case['vcfeval']) / 'fp.vcf.gz')})
        if not xs:
            raise ValueError(f'No input datasets for {split}')
        x, y = np.concatenate(xs), np.concatenate(ys)
        if split == 'train':
            train_regions = regions
            if min(np.bincount(y, minlength=2)) < 50:
                raise ValueError(f'Training requires at least 50 positives and 50 negatives: {dataset_records[split]}')
            standard = StandardScaler().fit(x)
            logistic = LogisticRegression(C=0.2, max_iter=2000).fit(standard.transform(x), y)
            coef = logistic.coef_[0] / standard.scale_
            intercept = float(logistic.intercept_[0] - np.dot(coef, standard.mean_))
        else:
            if any(a == d and b < f and e < c for a,b,c in train_regions for d,e,f in regions):
                raise ValueError('Training and calibration regions overlap')
            groups = np.asarray(groups)
            original = np.concatenate(originals)
            supported = [g for g in sorted(set(groups)) if min(np.bincount(y[groups == g], minlength=2)) >= 10]
            if not supported:
                raise ValueError(f'Calibration requires an assay with at least 10 positives and 10 negatives: {dataset_records[split]}')
            score = x @ coef + intercept
            chosen = None
            for p in np.linspace(0.05, 0.95, 37):
                cutoff = float(np.log(p / (1 - p)))
                prediction = score >= cutoff
                pooled = f1(y, prediction)
                if pooled <= f1(y, original):
                    continue
                if any(f1(y[groups == g], prediction[groups == g]) < f1(y[groups == g], original[groups == g])
                       for g in supported):
                    continue
                if chosen is None or (pooled, cutoff) > chosen[:2]:
                    chosen = (pooled, cutoff, prediction)
            if chosen is None:
                raise ValueError(f'No cutoff passed the preregistered development criterion: {dataset_records[split]}')
            _, cutoff, prediction = chosen
            metrics = {g: {'baseline_candidate_label_F1':f1(y[groups == g], original[groups == g]),
                           'trained_candidate_label_F1':f1(y[groups == g], prediction[groups == g])}
                       for g in sorted(set(groups))}
    model['indel_refinement'] = {'version':1, 'name':'v45-trained-allelic-logit', 'policy':'trained_allelic_logit',
        'feature_names':NAMES, 'minimum_effective_depth':MIN_DEPTH, 'coefficients':coef.tolist(),
        'intercept':intercept, 'cut_logit':cutoff, 'training':dataset_records,
        'calibration_label_scores':metrics, 'base_sha256':digest(base_path)}
    if evidence_views == {'original'}:
        model['indel_refinement'].update(version=2, name='v45-original-allelic-logit', evidence_view='original')
    with output.open('x') as writer:
        json.dump(model, writer, separators=(',', ':'), allow_nan=False)
        writer.write('\n')
    print(json.dumps({'sha256':digest(output), 'development':dataset_records, 'calibration':metrics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    prep = actions.add_parser('prepare')
    for name in ['source', 'base-model', 'directory']:
        prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--chrom', required=True)
    prep.add_argument('--evidence-view', choices=('canonical', 'original'), required=True)
    prep.add_argument('--start', type=int, required=True)
    prep.add_argument('--end', type=int, required=True)
    fit_action = actions.add_parser('fit')
    for name in ['manifest', 'base-model', 'output']:
        fit_action.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.source, json.loads(args.base_model.read_text()), args.chrom, args.start, args.end, args.directory, args.evidence_view)
    else:
        fit(args.manifest, args.base_model, args.output)


if __name__ == '__main__':
    main()
