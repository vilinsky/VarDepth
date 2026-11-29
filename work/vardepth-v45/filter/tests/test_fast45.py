"""Adversarial parity checks for the opt-in paired audit."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pysam

FILTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FILTER))
from apply44 import apply, invariant
from fast45 import PairedAudit


def header():
    h = pysam.VariantHeader()
    h.contigs.add('chr1', length=100000)
    h.add_sample('HG005')
    h.filters.add('LowQual', None, None, 'low')
    for k, n, t in [('GT', 1, 'String'), ('PS', 1, 'Integer'), ('X', 'R', 'Float'),
                    ('AD', 'R', 'Integer'), ('TXT', 1, 'String'), ('DP', 1, 'Integer')]:
        h.formats.add(k, n, t, k)
    for k, n, t in [('FLAG', 0, 'Flag'), ('LABELS', '.', 'String'), ('AF', 'A', 'Float'),
                    ('END', 1, 'Integer')]:
        h.info.add(k, n, t, k)
    return h


def record(h):
    r = h.new_record(contig='chr1', start=30, alleles=('A', 'C'), id='record', qual=20)
    c = r.samples[0]
    c['GT'] = (0, 1)
    c.phased = True
    c['PS'] = 12
    c['X'] = (0., 1.)
    c['AD'] = (10, 11)
    c['TXT'] = 'text'
    c['DP'] = 21
    r.info['FLAG'] = True
    r.info['LABELS'] = ('tag1', 'tag2')
    r.info['AF'] = (.5,)
    r.filter.add('PASS')
    return r


class AuditTest(unittest.TestCase):
    def test_arbitrary_fields_phase_and_subprint_float(self):
        next_float = struct.unpack('>f', bytes.fromhex('3f800001'))[0]
        changes = {
            'phase': lambda r: setattr(r.samples[0], 'phased', False),
            'gt': lambda r: r.samples[0].__setitem__('GT', (1, 1)),
            'ps': lambda r: r.samples[0].__setitem__('PS', 13),
            'aux_float': lambda r: r.samples[0].__setitem__('X', (0., next_float)),
            'negative_zero': lambda r: r.samples[0].__setitem__('X', (-0., 1.)),
            'arbitrary_format': lambda r: r.samples[0].__setitem__('TXT', 'other'),
            'ad': lambda r: r.samples[0].__setitem__('AD', (10, 12)),
            'qual': lambda r: setattr(r, 'qual', None),
            'id': lambda r: setattr(r, 'id', 'other'),
            'alleles': lambda r: setattr(r, 'alleles', ('A', 'G')),
            'flag': lambda r: r.info.__delitem__('FLAG'),
            'arbitrary_info': lambda r: r.info.__setitem__('LABELS', ('x', 'y')),
            'missing_info': lambda r: r.info.__setitem__('AF', (None,)),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                audit = PairedAudit()
                r = record(header())
                before = audit(r)
                self.assertEqual(before, invariant(r))
                change(r)
                after = audit(r)
                self.assertEqual(after, invariant(r))
                self.assertNotEqual(before, after)

    def test_expected_changes_only_and_symbolic_span(self):
        h = header()
        h.info.add('V44OF', 1, 'String', 'prior')
        h.formats.add('V44P', 1, 'Float', 'score')
        r = record(h)
        audit = PairedAudit()
        before = audit(r)
        r.filter.clear()
        r.filter.add('LowQual')
        r.info['V44OF'] = 'PASS'
        r.samples[0]['V44P'] = .5
        self.assertEqual(before, audit(r))
        r = h.new_record(contig='chr1', start=100, stop=120, alleles=('A', '<DEL>'))
        audit(r)
        r.stop = 121
        with self.assertRaisesRegex(ValueError, 'span'):
            audit(r)

    def test_corrupted_call_prevents_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'input.vcf'
            target = Path(tmp)/'out.vcf.gz'
            h = header()
            with pysam.VariantFile(source, 'w', header=h) as f:
                f.write(record(h))
            audit = PairedAudit()
            def inject(r):
                if audit.pending is not None:
                    r.samples[0].phased = not r.samples[0].phased
                return audit(r)
            with patch('apply44.invariant', inject), self.assertRaisesRegex(ValueError, 'phase changed'):
                apply(source, target, FILTER/'model44.json')
            for p in [target, Path(str(target)+'.filter.json'), Path(str(target)+'.tbi')]:
                self.assertFalse(p.exists())


if __name__ == '__main__':
    unittest.main()
