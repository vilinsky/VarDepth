"""Measure allele sequences between two flanks shared by the local haplotypes."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from context47 import DNA, MATCH, reference_span, supports_read

ANCHOR = 6
REF, ALT, OTHER, CONFLICT = range(4)


@dataclass(frozen=True)
class Window:
    left: int
    right: int
    left_seq: str
    right_seq: str
    ref: str
    alt: str
    shifts: int


def window(key, reference):
    pos, ref, alt = key
    if len(ref) == len(alt) or ref[0] != alt[0]:
        return None
    left = pos + 1 - ANCHOR
    _, past_repeat = reference_span(key, reference)
    right = past_repeat - 2
    left_seq = reference[max(0, left):pos + 1]
    right_seq = reference[right:right + ANCHOR]
    ref_seq = reference[pos + 1:right]
    alt_seq = alt[1:] + reference[pos + len(ref):right]
    if left < 0 or right < pos + len(ref) or len(right_seq) < ANCHOR:
        return None
    if max(len(ref_seq), len(alt_seq)) > 90 or not set(left_seq + right_seq + ref_seq + alt_seq) <= DNA:
        return None
    return Window(left, right, left_seq, right_seq, ref_seq, alt_seq, right - pos - len(ref))


def match_runs(read):
    """Map reference intervals to query offsets without assuming the indel's CIGAR position."""
    ref, query = read.reference_start, 0
    blocks = []
    skips = []
    for operation, size in read.cigartuples or ():
        if operation in MATCH:
            if blocks and blocks[-1][1] == ref and blocks[-1][2] + ref - blocks[-1][0] == query:
                start, _, offset = blocks[-1]
                blocks[-1] = (start, ref + size, offset)
            else:
                blocks.append((ref, ref + size, query))
            ref += size
            query += size
        elif operation == 1 or operation == 4:
            query += size
        elif operation == 2:
            ref += size
        elif operation == 3:
            skips.append((ref, ref + size))
            ref += size
    return blocks, skips


def offset(blocks, pos):
    for start, stop, query in blocks:
        if start <= pos and pos + ANCHOR <= stop:
            return query + pos - start
    return None


def equal_or_one(left, right, allow_one):
    return len(left) == len(right) and (left == right or (
        allow_one and sum(a != b for a, b in zip(left, right)) == 1))


def anchored_allele(candidate, blocks, skips, seq, quality):
    if any(start < candidate.right and stop > candidate.left + ANCHOR for start, stop in skips):
        return None
    lo = offset(blocks, candidate.left)
    hi = offset(blocks, candidate.right)
    if lo is None or hi is None or hi < lo + ANCHOR or hi + ANCHOR > len(seq):
        return None
    a, b = seq[lo:lo + ANCHOR], seq[hi:hi + ANCHOR]
    if (not equal_or_one(a, candidate.left_seq, True) or not equal_or_one(b, candidate.right_seq, True)
            or min(quality[lo:lo + ANCHOR]) < 18 or min(quality[hi:hi + ANCHOR]) < 18):
        return None
    middle = seq[lo + ANCHOR:hi]
    inside_quality = quality[lo + ANCHOR:hi]
    if not set(middle) <= DNA or (inside_quality and min(inside_quality) < 12):
        return None
    ref = equal_or_one(middle, candidate.ref, len(middle) >= 9)
    alt = equal_or_one(middle, candidate.alt, len(middle) >= 9)
    if ref or alt:
        return REF if ref else ALT
    # A linked substitution can change the sequence without contradicting the repeat length.
    return None if len(middle) in (len(candidate.ref), len(candidate.alt)) else OTHER


@dataclass(frozen=True)
class Support:
    ref: int = 0
    alt: int = 0
    other: int = 0
    ambiguous: int = 0
    alt_starts: int = 0
    alt_orientations: int = 0
    shifts: int = 0

    @property
    def depth(self):
        return self.ref + self.alt + self.other

    @property
    def fraction(self):
        return self.alt / self.depth if self.depth else 0.


def collect(bam, chrom, reference, keys):
    windows = sorted((entry.left, key, entry) for key in keys
                     if (entry := window(key, reference)) is not None)
    if not windows:
        return {}
    starts = [start for start, _, _ in windows]
    libraries = {g['ID']: g.get('LB') or g['ID'] for g in bam.header.to_dict().get('RG', [])}
    fragments = defaultdict(dict)
    # Iterate each alignment once, comparing only windows it could fully span.
    for read in bam.fetch(chrom, starts[0], max(entry.right + ANCHOR for _, _, entry in windows)):
        if not supports_read(read, 20) or read.reference_end is None or read.query_sequence is None:
            continue
        lo = bisect_left(starts, read.reference_start)
        hi = bisect_right(starts, read.reference_end - 2 * ANCHOR)
        if lo >= hi:
            continue
        blocks, skips = match_runs(read)
        seq, quality = read.query_sequence.upper(), read.query_qualities
        library = libraries.get(read.get_tag('RG'), 'unknown') if read.has_tag('RG') else 'unknown'
        fragment = (library, read.query_name)
        for i in range(lo, hi):
            _, key, entry = windows[i]
            if entry.right + ANCHOR > read.reference_end:
                continue
            allele = anchored_allele(entry, blocks, skips, seq, quality)
            if allele is None:
                continue
            prior = fragments[key].get(fragment)
            if prior is not None and prior[0] != allele:
                fragments[key][fragment] = (CONFLICT, None, frozenset())
            elif prior is None:
                fragments[key][fragment] = (allele, read.reference_start, frozenset({read.is_reverse}))
            elif allele == ALT:
                fragments[key][fragment] = (allele, min(prior[1], read.reference_start),
                                             prior[2] | {read.is_reverse})
    result = {}
    for _, key, entry in windows:
        counts = [0] * 4
        alt_starts, orientations = set(), set()
        for call, start, strands in fragments.get(key, {}).values():
            counts[call] += 1
            if call == ALT:
                alt_starts.add(start)
                orientations.update(strands)
        result[key] = Support(*counts, len(alt_starts), len(orientations), entry.shifts)
    return result
