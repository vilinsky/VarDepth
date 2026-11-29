"""Apply the v46 assay recipe to one v42 sensitivity VCF; WGS reuses v45 exactly."""
import argparse
import json
from pathlib import Path

from apply44 import apply, sha
from fast45 import PairedAudit
from sparse46 import ASSAYS, SparsePolicy

FILTER = Path(__file__).resolve().parent


def run(source, output, assay, capture=None, policy=FILTER/'model46_sparse.json'):
    if assay not in (*ASSAYS, 'wgs'):
        raise ValueError(f'Unknown assay: {assay}')
    if (assay in ('wes','hybrid')) != (capture is not None):
        raise ValueError('Supply the capture BED for WES and hybrid only')
    parent = FILTER/('model44.json' if assay=='lowpass' else 'model45_indel.json')
    sparse = None if assay=='wgs' else SparsePolicy(policy,assay,sha(parent))
    audit = PairedAudit()
    result = apply(source,output,parent,capture,sparse_policy=sparse,record_audit=audit)
    if audit.pending is not None:
        raise RuntimeError('Unmatched audit invocation')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assay',choices=(*ASSAYS,'wgs'),required=True)
    p.add_argument('--capture',type=Path)
    p.add_argument('--policy',type=Path,default=FILTER/'model46_sparse.json')
    args=p.parse_args()
    print(json.dumps(run(args.source,args.output,args.assay,args.capture,args.policy)))
