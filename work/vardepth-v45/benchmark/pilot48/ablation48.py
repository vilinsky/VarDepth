"""Measure the separately registered repeat and SNP changes on the frozen holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from drive48 import candidate, invoke, wait_for

ARMS = {'repeat': ('wgs', 'lowpass', 'hybrid'), 'panel-only': ('lowpass', 'hybrid')}


def run(root, study, split, name, mode, policy):
    wait_for([split / 'anchors' / (mode + '.json')])
    arm = 'ablation-' + name
    candidate(root, study, split, mode, arm, policy)
    if name == 'repeat':
        directory = study / 'tandem'
        directory.mkdir(exist_ok=True)
        out = directory / f'{mode}-{arm}.json'
        if not out.is_file():
            invoke([sys.executable, root / 'base/benchmark/pilot47/score47.py',
                    '--root', study, '--program', root / 'base/benchmark', '--sdf', root / 'chr22.sdf',
                    '--jar', root / 'package/RTG.jar', '--coverage', mode, '--method', arm,
                    '--source', study / 'trials' / arm / (mode + '.vcf.gz'),
                    '--subset', root / 'package/GRCh38_AllTandemRepeats.bed.gz', '--output', out],
                   out.with_suffix('.log'))


def main(root):
    study, split = root / 'study/confirm', root / 'study/split-confirm'
    calibration = root / 'calibration'
    wait_for([calibration / 'FREEZE.json'], hours=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, root, study, split, name, mode, calibration / (name + '.json'))
                for name, modes in ARMS.items() for mode in modes]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    main(p.parse_args().root.resolve())
