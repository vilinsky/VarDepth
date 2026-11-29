"""Close the pilot by verifying policies, matched inputs and all available comparisons."""
import argparse
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pilot47'))
from prepare47 import digest
from run47 import MODES

METHODS = ('v46r', 'split', 'v47', 'v48', 'deepvariant', 'quilt2')


def load(path):
    return json.loads(path.read_bytes())


def check(root):
    study = root / 'study/confirm'
    sample = load(study / 'data/INPUTS.json')
    policy = root / 'calibration/selected.json'
    freeze = load(root / 'calibration/FREEZE.json')
    if freeze['policy_sha256'] != digest(policy) or freeze['confirmation_used_for_selection']:
        raise ValueError('Policy changed or was not frozen independently of confirmation')
    versioned = [HERE / 'drive48.py', root / 'base/caller/anchored_reconcile48.py',
                 root / 'base/caller/postlib/anchored48.py', root / 'base/caller/split_context47.py',
                 root / 'package/v47-policy.json']
    if any(digest(path) != freeze['code'][path.name] for path in versioned):
        raise ValueError('Code changed after the frozen selection')
    if not load(study / 'data/PANEL.json')['target_and_parents_absent']:
        raise ValueError('Family exclusion was not verified')
    cases = {}
    for mode in MODES:
        records = {name: load(study / 'scores' / f'{mode}-{name}.json') for name in METHODS}
        master = records['v48']
        for name, record in records.items():
            if record['sample'] != sample['sample'] or record['assay'] != mode:
                raise ValueError(f'Unexpected sample or mode for {name}')
            for field in ('mask', 'truth_sha256', 'reference_sha256', 'engine_sha256', 'region_bed0'):
                if record[field] != master[field]:
                    raise ValueError(f'Unmatched {field} for {mode} {name}')
        native = load(study / 'native' / mode / 'FINAL.json')
        base = study / 'base' / mode / 'calls.vcf.gz'
        v47 = study / 'v47' / (mode + '.vcf.gz')
        split = root / 'study/split-confirm/base' / mode / 'calls.vcf.gz'
        v48 = study / 'trials/v48' / (mode + '.vcf.gz')
        controlled = {'v46r': base, 'v47': v47, 'split': split, 'v48': v48}
        timing = {'native_seconds': native['native_wall_s'], 'native_guard_seconds': native['post_wall_s'],
                  'v47_reconciliation_seconds': load(Path(str(v47) + '.json'))['seconds'],
                  'v48_anchored_evidence_seconds': load(root / 'study/split-confirm/anchors' /
                                                       (mode + '.json'))['wall_seconds'],
                  'v48_reconciliation_seconds': load(Path(str(v48) + '.json'))['wall_seconds']}
        for tool in ('deepvariant', 'quilt2'):
            d = study / tool / mode
            receipt = load(d / 'complete.json')
            if (receipt['truth_used_for_calling'] or receipt['input_bam_sha256'] != native['input_bam_sha256']
                    or native['input_bam_sha256'] != sample['data_sha256'][mode + '.bam']):
                raise ValueError(f'{tool} used different reads or had access to truth')
            if tool == 'quilt2' and receipt['panel']['source_sha256'] != native['input_panel_sha256']:
                raise ValueError('Imputation pipelines used different panel bytes')
            controlled[tool] = d / 'calls.vcf.gz'
            timing[tool + '_seconds'] = receipt['wall_seconds']
        if any(digest(path) != records[name]['query_sha256'] for name, path in controlled.items()):
            raise ValueError(f'Calls for {mode} differ from the evaluated files')
        cases[mode] = {'scores_verified': sorted(records), 'timings': timing,
                       'query_sha256': {name: record['query_sha256'] for name, record in records.items()}}
    if cases['wes']['query_sha256']['v47'] != cases['wes']['query_sha256']['v48']:
        raise ValueError('The WES protection changed the result')
    w = study / 'v47/wes.vcf.gz.tbi'
    n = study / 'trials/v48/wes.vcf.gz.tbi'
    if digest(w) != digest(n):
        raise ValueError('The protected WES index changed')
    stats = load(study / 'PAIRED.json')
    primary = [row for row in stats['comparisons'] if
               row['scope'] == 'all' and row['control'] in ('deepvariant', 'quilt2')]
    if len(primary) != stats['comparisons_primary']:
        raise ValueError('Missing primary comparisons')
    positive = sum(r['statistics'] is not None and r['statistics']['delta_f1'] > 0 for r in primary)
    strict = sum(r['statistics'] is not None and r['statistics']['one_sided_lower_adjusted_18'] > 0
                 for r in primary)
    return {'sample': sample['sample'], 'all_six_modes_verified': True, 'cases': cases,
            'wes_vcf_and_index_identical_to_v47': True, 'policy_sha256': freeze['policy_sha256'],
            'primary_comparisons': len(primary), 'positive_point_estimates': positive,
            'positive_adjusted_lower_limits': strict, 'quilt2_indel_available': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    with (a.root / 'VERIFIED.json').open('x') as f:
        json.dump(check(a.root.resolve()), f, indent=2)
        f.write('\n')
