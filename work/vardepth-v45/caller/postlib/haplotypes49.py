"""Observe local haplotype sequences and score two alleles per physical fragment."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
import math

import edlib

from anchored48 import ANCHOR, equal_or_one, match_runs, offset
from context47 import DNA, supports_read


@dataclass(frozen=True)
class Edit:
    position: int
    ref: str
    alt: str


def render(start, reference, edits):
    """Apply compatible edits to one chromosome copy, retaining reference between them."""
    cursor, parts = 0, []
    for event in sorted(edits, key=lambda e: (e.position, len(e.ref), e.alt)):
        i = event.position - start
        if i < cursor or reference[i:i + len(event.ref)] != event.ref:
            return None
        parts.extend((reference[cursor:i], event.alt))
        cursor = i + len(event.ref)
    return ''.join(parts) + reference[cursor:]


def copies(start, reference, rows):
    """Enumerate phase-compatible edits where within-block phase is unknown."""
    edits = []
    phase_groups = {}
    for n, row in enumerate(rows):
        gt = row.samples[0]['GT']
        if len(gt) != 2 or None in gt or any(not set(row.alleles[g]) <= DNA for g in gt):
            return []
        allele_edits = tuple(Edit(row.start, row.ref, row.alleles[g]) if g else None for g in gt)
        group = None
        if gt[0] != gt[1]:
            phase = row.samples[0].get('PS') if row.samples[0].phased else None
            key = ('phase', phase) if phase is not None else ('row', n)
            group = phase_groups.setdefault(key, len(phase_groups))
        edits.append((allele_edits, group))
    if len(phase_groups) > 5:
        return []
    possible = {}
    for switches in product((0, 1), repeat=max(0, len(phase_groups) - 1)):
        orientation = (0, *switches)
        paths = [[], []]
        for pair, group in edits:
            if group is not None and orientation[group]:
                pair = pair[::-1]
            for dest, event in zip(paths, pair):
                if event is not None:
                    dest.append(event)
        hap = tuple(render(start, reference, path) for path in paths)
        if None not in hap:
            possible.setdefault(tuple(sorted(hap)), paths)
    return sorted(possible.items())


@dataclass(frozen=True)
class Observation:
    sequence: str
    direction: str
    start: int
    reverse: bool
    relocated: bool = False


def locate(blocks, position, bases, sequence, quality, relocate):
    index = offset(blocks, position)
    if index is not None and 0 <= index <= len(sequence) - ANCHOR and min(quality[index:index + ANCHOR]) >= 18:
        if equal_or_one(sequence[index:index + ANCHOR], bases, True):
            return index, False
    if not relocate:
        return None, False
    # Search near the alignment, and require a unique exact anchor at high quality.
    if index is None:
        nearest = min(blocks, key=lambda run: min(abs(run[0] - position), abs(run[1] - position)), default=None)
        if nearest is None or not nearest[0] - 8 <= position < nearest[1] + 8:
            return None, False
        index = nearest[2] + position - nearest[0]
    sites = []
    for pos in range(max(0, index - 8), min(len(sequence) - ANCHOR, index + 8) + 1):
        if sequence.startswith(bases, pos) and min(quality[pos:pos + ANCHOR]) >= 20:
            sites.append(pos)
    return (sites[0], True) if len(sites) == 1 else (None, False)


def observe(read, start, stop, reference):
    if not supports_read(read, 20) or read.query_sequence is None or read.reference_end is None:
        return None
    blocks, skips = match_runs(read)
    if any(a < stop and b > start for a, b in skips):
        return None
    sequence, quality = read.query_sequence.upper(), read.query_qualities
    left, moved_a = locate(blocks, start - ANCHOR, reference[start - ANCHOR:start], sequence, quality, True)
    right, moved_b = locate(blocks, stop, reference[stop:stop + ANCHOR], sequence, quality, True)
    if left is not None and right is not None and left + ANCHOR <= right:
        lo, hi, mode = left + ANCHOR, right, 'full'
    elif left is not None and read.reference_end <= stop:
        lo, hi, mode = left + ANCHOR, read.query_alignment_end, 'left'
    elif right is not None and read.reference_start >= start:
        lo, hi, mode = read.query_alignment_start, right, 'right'
    else:
        return None
    if lo > hi or hi - lo > 150 or (mode != 'full' and hi - lo < 8):
        return None
    text = sequence[lo:hi]
    if not set(text) <= DNA or (quality[lo:hi] and min(quality[lo:hi]) < 12):
        return None
    return Observation(text, mode, read.reference_start, read.is_reverse, moved_a or moved_b)


def deduplicate(observations):
    values = list(observations)
    full = [value for value in values if value.direction == 'full']
    if full:
        if len({value.sequence for value in full}) != 1:
            return None
        return min(full, key=lambda value: (value.relocated, value.start, value.reverse))
    return max(values, key=lambda value: (len(value.sequence), not value.relocated), default=None)


def distance(observation, haplotype):
    query = observation.sequence
    if observation.direction == 'full':
        return 0 if query == haplotype else edlib.align(query, haplotype, mode='NW', task='distance')['editDistance']
    if observation.direction == 'right':
        query, haplotype = query[::-1], haplotype[::-1]
    return edlib.align(query, haplotype, mode='SHW', task='distance')['editDistance']


def mix_log(da, db):
    # Error floor keeps isolated noisy sequences from dominating an otherwise consistent genotype.
    a, b = (math.exp(-3.6 * min(3, d)) for d in (da, db))
    return math.log(0.5 * (a + b) + 0.0004)


def novel_pairs(sequences):
    return set(combinations_with_replacement(sorted(sequences), 2))


def choose(current, candidates, observations, partial, margin, min_alt, min_depth=9, admissible=None):
    """Return a better-supported diploid genotype, or leave the existing calls intact."""
    reads = [r for r in observations if (partial or (r.direction == 'full' and not r.relocated))]
    full = [i for i, r in enumerate(reads) if r.direction == 'full']
    if len(full) < min_depth:
        return None
    sequences = {s for pair in (current | candidates) for s in pair}
    d = {s: [distance(r, s) for r in reads] for s in sequences}

    def likelihood(pair):
        return sum(mix_log(a, b) * (1 if r.direction == 'full' else .25)
                   for a, b, r in zip(d[pair[0]], d[pair[1]], reads))

    old = max(likelihood(pair) for pair in current)
    possible = []
    for pair in sorted(candidates - current):
        gain = likelihood(pair) - old
        homozygous = pair[0] == pair[1]
        dosage_change = homozygous and any(pair[0] in old_pair for old_pair in current)
        threshold = (4 if partial else 5) if dosage_change else margin
        if gain < threshold:
            continue
        a, b = (d[s] for s in pair)
        voters = ([i for i in full if a[i] <= 1 and (pair[0] == pair[1] or a[i] < b[i])],
                  [i for i in full if b[i] <= 1 and (pair[0] == pair[1] or b[i] < a[i])])
        if homozygous:
            required = .89 if dosage_change else .80
            if len(voters[0]) < max(min_depth, math.ceil(required * len(full))):
                continue
        elif min(map(len, voters)) < max(min_alt, math.ceil(.16 * len(full))):
            continue
        if any(len({reads[i].start for i in group}) < min_alt or
               (len(group) < 6 and len({reads[i].reverse for i in group}) < 2) for group in voters):
            continue
        if len({*voters[0], *voters[1]}) < .73 * len(full):
            continue
        possible.append((gain, pair, [len(group) for group in voters], len(full)))
    return next((result for result in sorted(possible, reverse=True)
                 if admissible is None or admissible(result[1])), None)


def de_novo(observations, allow_moved, limit=4):
    counts = Counter(r.sequence for r in observations if r.direction == 'full' and (allow_moved or not r.relocated))
    return {s for s, n in counts.most_common(limit) if n >= 3}
