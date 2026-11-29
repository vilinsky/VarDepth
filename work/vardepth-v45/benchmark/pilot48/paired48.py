"""Compute paired block-bootstrap F1 differences from RTG's four genotype splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pysam

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'pilot47'))
from compact45 import call_class
from indel_errors45 import bin_indel, count_metrics
from run47 import MODES, invoke

PARTS = (('truth_tp', 'tp-baseline'), ('query_tp', 'tp'), ('fp', 'fp'), ('fn', 'fn'))
BLOCK = 100_000
BOOTSTRAPS = 12_000
SEED = 4802
# Six modes, with two endpoints for DeepVariant and one for QUILT2.
PRIMARY = len(MODES) * 3


def counts(root, mode, tool, scope, category):
    score = json.loads((root / 'scores' / f'{mode}-{tool}.json').read_bytes())
    _, start, end = score['region_bed0']
    blocks = np.zeros(((end - start + BLOCK - 1) // BLOCK, 4), dtype=np.int64)
    reference = score['metrics'][scope]
    known = reference['classes']['SNP'] if category == 'SNP' else reference['short_indels_1_50']
    if known is None:
        return None, score
    root = root / 'errors' / f'{mode}-{tool}' / scope
    classify = ((lambda row: call_class(row) == 'SNP') if category == 'SNP'
                else (lambda row: bin_indel(row) in ('1-5', '6-25', '26-50')))
    for col, (_, name) in enumerate(PARTS):
        with pysam.VariantFile(root / (name + '.vcf.gz')) as vcf:
            for row in vcf:
                if classify(row):
                    if not start <= row.start < end:
                        raise ValueError('RTG scored a genotype outside the reporting interval')
                    blocks[(row.start - start) // BLOCK, col] += 1
    if list(blocks.sum(axis=0)) != [known[key] for key, _ in PARTS]:
        raise ValueError(f'Block counts disagree with RTG {mode} {tool} {scope} {category}')
    return blocks, score


def f1_matrix(array):
    truth_tp, query_tp, fp, fn = np.moveaxis(array.astype(float), -1, 0)
    denominator = query_tp * (truth_tp + fn) + truth_tp * (query_tp + fp)
    return np.divide(2 * query_tp * truth_tp, denominator,
                     out=np.zeros_like(denominator), where=denominator > 0)


def paired(candidate, control):
    if not np.array_equal(candidate[:, (0, 3)].sum(axis=1), control[:, (0, 3)].sum(axis=1)):
        raise ValueError('Compared calls changed the truth denominator by block')
    drew = np.random.default_rng(SEED).integers(0, len(candidate), (BOOTSTRAPS, len(candidate)))
    cand_draws, ctrl_draws = candidate[drew].sum(axis=1), control[drew].sum(axis=1)
    informative = (cand_draws[:, 0] + cand_draws[:, 3]) > 0
    if not np.any(informative):
        return None
    diffs = f1_matrix(cand_draws[informative]) - f1_matrix(ctrl_draws[informative])
    lower, upper = np.quantile(diffs, [.025, .975]).tolist()
    cand_summary, ctrl_summary = f1_matrix(candidate.sum(axis=0)), f1_matrix(control.sum(axis=0))
    return {'delta_f1': float(cand_summary - ctrl_summary), 'paired_ci95': [lower, upper],
            'one_sided_lower_adjusted_18': float(np.quantile(diffs, .05 / PRIMARY)),
            'informative_draws': int(informative.sum()),
            'truth_informative_blocks': int(np.count_nonzero(candidate[:, 0] + candidate[:, 3]))}


def result(study):
    rows = []
    for mode in MODES:
        scopes = ['all']
        if mode in ('hybrid', 'wes'):
            scopes += ['outside' if mode == 'hybrid' else 'capture']
        for scope in scopes:
            for category in ('SNP', 'indel'):
                call, receipt = counts(study, mode, 'v48', scope, category)
                methods = ['v47', 'split', 'deepvariant']
                if category == 'SNP':
                    methods += ['quilt2']
                for name in methods:
                    reference, control = counts(study, mode, name, scope, category)
                    for field in ('sample', 'truth_sha256', 'reference_sha256', 'engine_sha256'):
                        if receipt[field] != control[field]:
                            raise ValueError(f'{field} differs in the paired comparison')
                    if receipt['mask'][scope] != control['mask'][scope]:
                        raise ValueError('The same mask must be used in paired scoring')
                    stats = paired(call, reference)
                    totals = {label: count_metrics(dict(zip((key for key, _ in PARTS), stratum.sum(axis=0))))
                              for label, stratum in (('v48', call), (name, reference))}
                    rows.append({'mode': mode, 'scope': scope, 'category': category, 'control': name,
                                 'counts_and_f1': totals, 'statistics': stats})
    return {'method': 'paired percentile bootstrap on contiguous 100 kb blocks within HG001',
            'bootstrap_seed': SEED, 'draws': BOOTSTRAPS, 'comparisons_primary': PRIMARY,
            'scope_of_evidence': 'one individual, one chromosome interval, six measured profiles',
            'quilt2_short_indels': None, 'comparisons': rows}


def complete(root):
    study = root / 'study/confirm'
    out = study / 'tandem'
    out.mkdir(exist_ok=True)
    sources = {
        'v47': lambda m: study / 'v47' / (m + '.vcf.gz'),
        'v48': lambda m: study / 'trials/v48' / (m + '.vcf.gz'),
        'split': lambda m: root / 'study/split-confirm/base' / m / 'calls.vcf.gz',
        'v46r': lambda m: study / 'base' / m / 'calls.vcf.gz',
        'deepvariant': lambda m: study / 'deepvariant' / m / 'calls.vcf.gz',
    }
    jobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for mode in ('lowpass', 'wgs2', 'wgs8', 'wgs', 'hybrid'):
            for method, path in sources.items():
                destination = out / f'{mode}-{method}.json'
                if destination.is_file():
                    continue
                command = [sys.executable, HERE.parent / 'pilot47/score47.py',
                           '--root', study, '--program', root / 'base/benchmark',
                           '--sdf', root / 'chr22.sdf', '--jar', root / 'package/RTG.jar',
                           '--coverage', mode, '--method', method, '--source', path(mode),
                           '--subset', root / 'package/GRCh38_AllTandemRepeats.bed.gz', '--output', destination]
                jobs.append(pool.submit(invoke, command, destination.with_suffix('.log')))
        for job in jobs:
            job.result()
    payload = result(study)
    target = study / 'PAIRED.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    complete(parser.parse_args().root.resolve())
