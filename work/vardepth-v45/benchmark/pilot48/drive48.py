"""Replay v47, select one anchored policy on HG005, then score it on HG001."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pilot47'))
from evidence47 import main as evidence
from prepare47 import digest
from rounds47 import candidate_run, stats, wait_for
from run47 import MODES, comparators, invoke, native_queue, score
from split_tables47 import run as split_features

HERE = Path(__file__).resolve().parent
SOURCES = ('glimpse', 'glimpse-flat', 'pileup', 'pileup2', 'freebayes')
PLAN = {
    # source, indel rule, SNP rule
    'replay': ('v47', 'off', 'off'),
    'split': ('split', 'off', 'off'),
    'repeat': ('v47', 'repeat', 'off'),
    'balanced': ('v47', 'balanced', 'balanced'),
    'strict': ('split', 'repeat', 'strict'),
    'sensitive': ('split', 'sensitive', 'sensitive'),
    'split-balanced': ('split', 'balanced', 'off'),
    'panel-only': ('v47', 'off', 'sensitive'),
}


def write(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def prepare(root):
    repo = root / 'base'
    if not (root / 'study/development/data/INPUTS.json').exists():
        staging = root / 'stage-development'
        invoke([sys.executable, repo / 'benchmark/pilot47/prepare47.py', '--source', root / 'sources',
                '--dest', staging, '--protocol', root / 'protocol-dev.json'], root / 'prepare-development.log')
        (staging / 'development').rename(root / 'study/development')
    fasta = root / 'study/confirm/data/chr22.fa'
    if not (root / 'chr22.sdf/mainIndex').is_file():
        invoke(['java', '-jar', root / 'package/RTG.jar', 'format', '-o', root / 'chr22.sdf', fasta],
               root / 'sdf.log')
    for label in ('development', 'confirm'):
        study = root / 'study' / label
        data = study / 'data'
        for name in ('scores', 'errors', 'tables'):
            (study / name).mkdir(exist_ok=True)
        panel_receipt = data / 'PANEL.json'
        if not panel_receipt.is_file():
            lo, hi = json.loads((data / 'INPUTS.json').read_bytes())['input_bed0']
            panel = data / 'panel.bcf'
            log = study / 'panel.log'
            invoke(['bcftools', 'view', '--no-version', '-r', f'chr22:{lo + 1}-{hi}',
                    '-Ob', '-o', panel, root / 'panel/panel.bcf'], log)
            invoke(['bcftools', 'index', '-f', panel], log)
            invoke([sys.executable, repo / 'benchmark/pilot47/verify_panel.py', '--data', data,
                    '--panel', panel, '--out', panel_receipt], log)
    (root / 'STUDY_READY').touch()


def split_study(root, study):
    split = root / 'study' / ('split-' + study.name)
    for name in ('base', 'tables', 'anchors'):
        (split / name).mkdir(parents=True, exist_ok=True)
    for name in ('raw', 'evidence', 'data'):
        link = split / name
        if not link.is_symlink():
            link.symlink_to(study / name, target_is_directory=True)
    return split


def baseline(root, study, split, mode):
    split_features(root, study, split, mode, SOURCES)
    policy = root / 'package/v47-policy.json'
    folder = study / 'v47'
    folder.mkdir(exist_ok=True)
    candidate_run(root, study, policy, mode, 'v47', folder, keep_errors=study.name == 'confirm')
    call = split / 'base' / mode / 'calls.vcf.gz'
    score(root, root / 'base', study, mode, 'split', call, keep=study.name == 'confirm')
    d = study / 'data'
    anchors = split / 'anchors' / (mode + '.json')
    if not anchors.exists():
        invoke([sys.executable, root / 'base/caller/anchored_reconcile48.py', 'prepare',
                '--table', split / 'tables' / (mode + '.npz'), '--bam', d / (mode + '.bam'),
                '--reference', d / 'chr22.fa', '--out', anchors], anchors.with_suffix('.log'))


def candidate(root, study, split, mode, name, policy, keep_errors=False):
    selected = json.loads(policy.read_bytes())[mode]
    if selected['source'] == 'split':
        source = split / 'base' / mode / 'calls.vcf.gz'
    else:
        source = study / 'v47' / (mode + '.vcf.gz')
    folder = study / 'trials' / name
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / (mode + '.vcf.gz')
    flag = Path(str(out) + '.json')
    if not flag.is_file():
        invoke([sys.executable, root / 'base/caller/anchored_reconcile48.py', 'apply',
                '--table', split / 'tables' / (mode + '.npz'), '--evidence', split / 'anchors' / (mode + '.json'),
                '--source', source, '--reference', study / 'data/chr22.fa', '--policy', policy, '--out', out],
               folder / (mode + '.log'))
    score(root, root / 'base', study, mode, name, out, keep=keep_errors)


def calibrate(root, study, split):
    dev = root / 'calibration'
    dev.mkdir(exist_ok=True)
    files = {}
    for variant, (source, indel, snp) in PLAN.items():
        if variant in ('replay', 'split'):
            continue
        policy = files[variant] = dev / (variant + '.json')
        write(policy, {mode: {'source': source, 'snp': snp, 'indel': indel} for mode in MODES})
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(candidate, root, study, split, mode, name, policy)
                for mode in MODES for name, policy in files.items() if mode != 'wes']
        for job in jobs:
            job.result()
    winners, report = {}, {}
    for mode in MODES:
        if mode == 'wes':
            winners[mode] = dict(source='v47', indel='off', snp='off')
            report[mode] = {'selected': 'v47', 'reason': 'preserve all v47 WES genotypes exactly'}
            continue
        baseline_metrics = stats(study, mode, 'v47')
        report[mode] = {'v47': baseline_metrics, 'candidates': {}}
        ranked = [(0., 'v47')]
        for name in ['split', *files]:
            trial = stats(study, mode, name)
            delta = {k: trial[k] - v for k, v in baseline_metrics.items()}
            report[mode]['candidates'][name] = {'f1': trial, 'delta': delta}
            if delta and min(delta.values()) >= -1e-12 and sum(delta.values()) > 1e-12:
                ranked.append((sum(delta.values()), name))
        _, selected = max(ranked)
        source, indel, snp = PLAN['replay' if selected == 'v47' else selected]
        winners[mode] = dict(source=source, indel=indel, snp=snp)
        report[mode]['selected'] = selected
    policy = dev / 'selected.json'
    write(dev / 'selection.json', report)
    write(policy, winners)
    root_files = [HERE / 'drive48.py', root / 'base/caller/anchored_reconcile48.py',
                  root / 'base/caller/postlib/anchored48.py', root / 'base/caller/split_context47.py',
                  root / 'package/v47-policy.json']
    write(dev / 'FREEZE.json', {'utc': datetime.now(timezone.utc).isoformat(), 'sample_development': 'HG005',
                               'sample_confirmation': 'HG001', 'policy_sha256': digest(policy),
                               'code': {p.name: digest(p) for p in root_files},
                               'confirmation_used_for_selection': False})


def evaluate(root, study, split):
    dev = root / 'calibration'
    wait_for([dev / 'FREEZE.json'], hours=2)
    policy = dev / 'selected.json'
    receipt = json.loads((dev / 'FREEZE.json').read_bytes())
    if receipt['policy_sha256'] != digest(policy):
        raise ValueError('Frozen policy was changed after selection')
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(candidate, root, study, split, mode, 'v48', policy, True) for mode in MODES]
        for job in jobs:
            job.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('prepare', 'native', 'evidence', 'development', 'confirm',
                                    'deepvariant', 'quilt2'))
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--cpus', default='12-17')
    p.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    a = p.parse_args()
    root = a.root.resolve()
    if a.kind == 'prepare':
        prepare(root)
        return
    wait_for([root / 'STUDY_READY'])
    if a.kind == 'native':
        native_queue(root, root / 'base', [(name, mode) for name in ('development', 'confirm') for mode in a.modes])
    elif a.kind == 'evidence':
        evidence(root, ['development', 'confirm'], SOURCES, a.modes)
    elif a.kind in ('deepvariant', 'quilt2'):
        comparators(root, root / 'base', root / 'study/confirm', a.kind, a.modes, a.cpus, keep_errors=True)
    else:
        study = root / 'study' / a.kind
        split = split_study(root, study)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(baseline, root, study, split, mode) for mode in MODES]
            for job in jobs:
                job.result()
        if a.kind == 'development':
            calibrate(root, study, split)
        else:
            evaluate(root, study, split)


if __name__ == '__main__':
    main()
