"""Optional paired field audit using the original v44 SHA-256 canonical JSON schema."""
import argparse
import importlib.util
import json
import marshal
import sys
from pathlib import Path


class PairedAudit:
    """Build the legacy JSON once when both full typed snapshots agree."""
    def __init__(self):
        self.pending = None
        self.encode = json.JSONEncoder(sort_keys=True, separators=(',', ':')).encode

    def __call__(self, record):
        info = dict(record.info.iteritems())
        info.pop('V44OF', None)
        calls = {}
        phase = {}
        for sample, call in record.samples.iteritems():
            fields = dict(call.iteritems())
            fields.pop('V44P', None)
            calls[sample] = fields
            phase[sample] = call.phased
        data = [record.chrom, record.start, record.id, record.alleles, record.qual,
                info, calls, phase]
        # marshal v2 has exact binary floats and no object-reference memoization.
        # These bytes are compared in memory only; nothing is deserialized.
        signature = marshal.dumps(data, 2)
        if self.pending is None:
            raw = self.encode(data).encode() + b'\n'
            self.pending = record, record.stop, signature, raw
            return raw
        original, stop, before, raw = self.pending
        self.pending = None
        if original is not record or stop != record.stop:
            raise ValueError('Audit record pair or represented span changed')
        if before == signature:
            return raw
        # Includes a changed field or changed iteration order. Use the original sorted
        # canonical encoding so the existing independent SHA-256 check decides.
        return self.encode(data).encode() + b'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--filter-dir', type=Path, default=Path(__file__).resolve().parent,
                   help='Directory containing the matching apply44.py and models')
    for name in ('source', 'output', 'model'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--library', type=Path, help='Optional original native tree scorer')
    p.add_argument('--indel-regions', type=Path, help='Restrict optional indel refinement to original anchors in this BED[.gz]')
    a = p.parse_args()
    sys.path.insert(0, str(a.filter_dir.resolve()))
    # An isolated module instance leaves the normal API and scorer untouched outside this process.
    spec = importlib.util.spec_from_file_location('paired_audit_filter', a.filter_dir/'apply44.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if a.library:
        from native44 import activate
        activate(a.library)
    audit = PairedAudit()
    module.invariant = audit
    original_write = module.write_batch

    def checked_write(*args):
        original_write(*args)
        if audit.pending is not None:
            raise RuntimeError('Unmatched audit invocation')

    module.write_batch = checked_write
    optional = {'indel_regions': a.indel_regions} if a.indel_regions is not None else {}
    print(json.dumps(module.apply(a.source, a.output, a.model, **optional)))


if __name__ == '__main__':
    main()
