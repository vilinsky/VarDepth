"""BED membership by original VCF anchor; coordinates never enter the filter model."""
from bisect import bisect_right
from collections import defaultdict
import gzip
import hashlib
import io
from pathlib import Path

RULE = 'original_VCF_POS_minus_one_in_BED_0based_half_open'


class IndelRegions:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        stream = io.BytesIO(raw)
        if raw.startswith(b'\x1f\x8b'):
            stream = gzip.GzipFile(fileobj=stream)
        spans = defaultdict(list)
        with io.TextIOWrapper(stream, encoding='utf-8-sig') as lines:
            for i, line in enumerate(lines, 1):
                fields = line.split()
                if not fields or fields[0].startswith('#') or fields[0] in ('track', 'browser'):
                    continue
                if len(fields) < 3 or fields[0] == '.' or not all(v.isascii() and v.isdecimal() for v in fields[1:3]):
                    raise ValueError(f'Invalid BED contig or coordinates on line {i}')
                start, end = map(int, fields[1:3])
                if start >= end:
                    raise ValueError(f'BED interval must have start < end on line {i}')
                spans[fields[0]].append((start, end))
        if not spans:
            raise ValueError('No intervals in indel BED')
        self.bounds = {}
        for chrom, entries in spans.items():
            bounds = []
            for start, end in sorted(entries):
                if bounds and start <= bounds[-1]:
                    bounds[-1] = max(bounds[-1], end)
                else:
                    bounds.extend((start, end))
            self.bounds[chrom] = bounds

    def validate(self, header):
        common = self.bounds.keys() & set(header.contigs)
        if not common:
            raise ValueError('Indel BED and VCF have no common contig names')
        for name in common:
            length = header.contigs[name].length
            if length is not None and self.bounds[name][-1] > length:
                raise ValueError(f'Indel BED interval exceeds VCF contig length for {name}')

    def contains(self, chrom, start):
        return bool(bisect_right(self.bounds.get(chrom, ()), start) % 2)
