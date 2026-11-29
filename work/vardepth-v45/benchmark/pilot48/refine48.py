"""Select read-backed high-depth rules on HG005 and evaluate them once on HG003."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

from drive48 import baseline, candidate, digest, invoke, score, split_study, wait_for, write

PROFILES = ('filter', 'indels', 'both', 'repeat-strong', 'single-read-caller')


def tandem(root, study, method, source):
    directory = study / 'tandem'
    directory.mkdir(exist_ok=True)
    out = directory / f'wgs-{method}.json'
    if not out.exists():
        invoke([sys.executable, root / 'base/benchmark/pilot47/score47.py',
                '--root', study, '--program', root / 'base/benchmark', '--sdf', root / 'chr22.sdf',
                '--jar', root / 'package/RTG.jar', '--coverage', 'wgs', '--method', method,
                '--source', source, '--subset', root / 'package/GRCh38_AllTandemRepeats.bed.gz',
                '--output', out], out.with_suffix('.log'))


def apply(root, study, split, settings, name):
    source = split / 'base/wgs/calls.vcf.gz'
    folder = study / 'refinement-calls'
    folder.mkdir(exist_ok=True)
    profile = json.loads(settings.read_bytes())['profile']
    out = folder / (name + '.vcf.gz')
    if not out.exists():
        if profile == 'split':
            shutil.copyfile(source, out)
            shutil.copyfile(str(source) + '.tbi', str(out) + '.tbi')
        else:
            invoke([sys.executable, root / 'base/caller/read_consensus48.py', '--source', source,
                    '--reference', study / 'data/chr22.fa', '--table', split / 'tables/wgs.npz',
                    '--evidence', split / 'anchors/wgs.json', '--settings', settings, '--out', out],
                   folder / (name + '.log'))
    score(root, root / 'base', study, 'wgs', name, out)
    tandem(root, study, name, out)


def measure(study, method):
    p = study / 'scores' / f'wgs-{method}.json'
    q = study / 'tandem' / f'wgs-{method}.json'
    overall = json.loads(p.read_bytes())['metrics']['all']
    repeats = json.loads(q.read_bytes())['metrics']['all']['short_indels_1_50']
    return {'snp_f1': overall['classes']['SNP']['f1'], 'indel_f1': overall['short_indels_1_50']['f1'],
            'tandem_f1': repeats['f1'], 'repeat_fp': repeats['fp'], 'repeat_fn': repeats['fn']}


def tune(root):
    dev = root / 'study/development'
    split = root / 'study/split-development'
    output = root / 'refinement'
    output.mkdir(exist_ok=True)
    wait_for([root / 'calibration/FREEZE.json', split / 'anchors/wgs.json'])
    tandem(root, dev, 'split', split / 'base/wgs/calls.vcf.gz')
    tandem(root, dev, 'v47', dev / 'v47/wgs.vcf.gz')
    variants = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = []
        for profile in PROFILES:
            name = 'refine-' + profile
            policy = output / (profile + '.json')
            write(policy, {'profile': profile})
            variants[profile] = name
            jobs.append(pool.submit(apply, root, dev, split, policy, name))
        for job in jobs:
            job.result()
    baseline_values = measure(dev, 'split')
    measured = {'split': baseline_values, 'v47': measure(dev, 'v47')}
    ranked = [(baseline_values['snp_f1'] + baseline_values['indel_f1'], -baseline_values['repeat_fp'], 'split')]
    for profile, method in variants.items():
        row = measured[profile] = measure(dev, method)
        if (row['repeat_fp'] <= baseline_values['repeat_fp']
                and row['snp_f1'] >= baseline_values['snp_f1'] - 1e-12
                and row['indel_f1'] > baseline_values['indel_f1'] + 1e-12):
            ranked.append((row['snp_f1'] + row['indel_f1'], -row['repeat_fp'], profile))
    selected = max(ranked)[2]
    write(output / 'selection.json', {'development': 'HG005', 'profiles': measured, 'selected': selected})
    policy = output / 'selected.json'
    write(policy, {'profile': selected})
    code = root / 'base/caller/read_consensus48.py'
    write(output / 'FREEZE.json', {'utc': datetime.now(timezone.utc).isoformat(),
                                  'policy_sha256': digest(policy), 'read_consensus_code_sha256': digest(code),
                                  'scored_holdout': 'HG003', 'holdout_results_used': False})


def confirm(root):
    study = root / 'study/hg003'
    wait_for([study / 'READY'])
    split = split_study(root, study)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(baseline, root, study, split, mode) for mode in ('wgs', 'wes')]:
            future.result()
    output = root / 'refinement'
    wait_for([output / 'FREEZE.json'])
    freeze = json.loads((output / 'FREEZE.json').read_bytes())
    policy = output / 'selected.json'
    if (freeze['policy_sha256'] != digest(policy) or freeze['holdout_results_used']
            or freeze['read_consensus_code_sha256'] != digest(root / 'base/caller/read_consensus48.py')):
        raise ValueError('Refinement was not frozen as registered')
    apply(root, study, split, policy, 'v48-refined')
    candidate(root, study, split, 'wes', 'v48-refined', root / 'calibration/selected.json')
    methods = ('v47', 'split', 'v48-refined', 'deepvariant', 'quilt2')
    wait_for([study / 'scores' / f'{mode}-{method}.json'
              for method in methods for mode in ('wgs', 'wes')])
    sources = {
        'v47': study / 'v47/wgs.vcf.gz',
        'split': split / 'base/wgs/calls.vcf.gz',
        'deepvariant': study / 'deepvariant/wgs/calls.vcf.gz',
    }
    for name, source in sources.items():
        tandem(root, study, name, source)
    wgs = {name: measure(study, name) for name in (*sources, 'v48-refined')}
    comparison = {}
    for mode in ('wgs', 'wes'):
        comparison[mode] = {
            name: json.loads((study / 'scores' / f'{mode}-{name}.json').read_bytes())
            for name in methods
        }
        expected = comparison[mode]['v48-refined']
        for name, r in comparison[mode].items():
            if r['sample'] != 'HG003' or any(r[k] != expected[k] for k in
                                            ('truth_sha256', 'reference_sha256', 'mask', 'engine_sha256')):
                raise ValueError(f'HG003 comparison differs for {mode} {name}')
    identical = comparison['wes']['v47']['query_sha256'] == comparison['wes']['v48-refined']['query_sha256']
    if not identical:
        raise ValueError('Refined policy modified the frozen WES VCF')
    write(study / 'REFINEMENT_VERIFIED.json', {'sample': 'HG003', 'wgs_summary': wgs,
                                              'wes_identical_to_v47': identical,
                                              'code_sha256': freeze['read_consensus_code_sha256'],
                                              'policy_sha256': freeze['policy_sha256']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('tune', 'confirm'))
    p.add_argument('--root', required=True, type=Path)
    a = p.parse_args()
    (tune if a.action == 'tune' else confirm)(a.root.resolve())
