"""Materialize three existing development windows and a previously unused HG006 window."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pilot49'))
from prepare49 import ensure_reference, one

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('labels', nargs='*', default=['holdout', 'dev001', 'dev003', 'dev004'])
    args = p.parse_args()
    root = args.root.resolve()
    ref = ensure_reference(root)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one, root, label, ref, fresh_sample='HG006',
                               core=(41_000_000, 45_000_000), bounds=(40_000_000, 46_000_000))
                   for label in args.labels]
        for future in futures:
            future.result()
