"""Portable assay-specific short-indel selection on the canonical called-allele view."""
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from features43 import NAMES as BASE_NAMES
from indel45 import NAMES as ALLELIC_NAMES, extract

SEQUENCE_NAMES = ['has_insertion', 'has_deletion', 'max_changed_run', 'event_period', 'change_gc_fraction']
NAMES = BASE_NAMES + ALLELIC_NAMES + SEQUENCE_NAMES
ASSAYS = ('lowpass', 'wes', 'hybrid')


def changed_bases(ref, alt):
    """Expose the changed portion after standard prefix/suffix trimming."""
    shared = min(len(ref), len(alt))
    left = 0
    while left < shared and ref[left] == alt[left]:
        left += 1
    right = 0
    while right < shared - left and ref[-1-right] == alt[-1-right]:
        right += 1
    longer = alt if len(alt) > len(ref) else ref
    return longer[left:len(longer)-right]


def supplementary(record, sample):
    alleles = [record.alleles[i] for i in sorted(set(record.samples[sample]['GT']) - {0})]
    strings = [changed_bases(record.ref, alt) for alt in alleles]
    event = max(strings, key=len)
    if not event:
        raise ValueError('Expected called short indel with changed sequence')
    run = max(len(list(group)) for _, group in groupby(event))
    period = next((k for k in range(1, min(4,len(event))+1) if event[k:] == event[:-k]), 5)
    sequence = [any(len(a)>len(record.ref) for a in alleles), any(len(a)<len(record.ref) for a in alleles),
                run, period, (event.count('G')+event.count('C'))/len(event)]
    return extract(record, sample) + sequence


def probability(model, x):
    """Apply the serialized numeric sklearn tree splits, including missing branches."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(NAMES):
        raise ValueError('Invalid sparse indel feature shape')
    # Tree thresholds are midpoint doubles, including adjacent representable float32s.
    x = x.astype(np.float64)
    scores = np.full(len(x), float(model['intercept']))
    for tree in model['trees']:
        pending = [(0,np.arange(len(x)))]
        while pending:
            index, rows = pending.pop()
            if not len(rows):
                continue
            node = tree[index]
            if len(node) == 1:
                scores[rows] += node[0]
                continue
            feature, threshold, missing_left, left, right = node
            col = x[rows,feature]
            take_left = np.where(np.isnan(col),missing_left,col <= (np.inf if threshold is None else threshold))
            pending.extend(((left,rows[take_left]),(right,rows[~take_left])))
    return 1/(1+np.exp(-np.clip(scores,-60,60)))


class SparsePolicy:
    def __init__(self, path, assay, parent_model_sha256):
        if assay not in ASSAYS:
            raise ValueError('A sparse policy requires lowpass, wes or hybrid')
        raw=Path(path).read_bytes()
        data=json.loads(raw)
        if data['schema']!='vardepth-sparse-indel-v1' or data['feature_names']!=NAMES:
            raise ValueError('Unsupported sparse indel policy')
        if data['parent_sha256'][assay]!=parent_model_sha256:
            raise ValueError('Sparse policy does not match the parent model')
        self.sha256=hashlib.sha256(raw).hexdigest()
        self.assay=assay
        self.model=data['assays'][assay]

    @property
    def active(self):
        return self.model is not None

    def decide(self, base, supplementary):
        x=np.column_stack((base,supplementary))
        return probability(self.model,x)>=self.model['threshold']
