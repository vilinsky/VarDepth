"""Optional high-depth indel acceptance policies. All decisions are genotype preserving."""
import math

import numpy as np

from features43 import infer


CHANNELS = ("AD", "AAD")
SUPPORT_NAMES = ("total", "min_alt_count", "min_alt_fraction", "worst_dosage_error")
POSTERIOR_NAMES = ("called_probability", "margin_to_best_alternative")
NAMES = [f"{tag}_{name}" for tag in CHANNELS for name in SUPPORT_NAMES] + [
    f"{tag}_{name}" for tag in ("GP", "NGP", "BGP") for name in POSTERIOR_NAMES
]
MIN_DEPTH = 10
FIXED = {
    "name": "v45-high-depth-allelic-consensus",
    "version": 1,
    "policy": "weak_support_consensus",
    "feature_names": NAMES,
    "minimum_effective_depth": MIN_DEPTH,
    "minimum_channel_depth": 10,
    "minimum_alt_molecules": 2,
    "minimum_alt_fraction": 0.10,
}


def _field(call, key):
    if key not in call:
        return None
    value = call.get(key)
    if not isinstance(value, (tuple, list)) or not value or any(x is None for x in value):
        return None
    if any(not math.isfinite(x) or x < 0 for x in value):
        return None
    return value


def extract(record, sample):
    """One vector on the declared evidence view, preserving its complete ALT denominator."""
    call = record.samples[sample]
    gt = call.get("GT")
    if not gt or None in gt or min(gt) < 0:
        raise ValueError("A complete nonreference diploid genotype is required")
    gt = tuple(sorted(gt))
    alt_indices = set(gt) - {0}
    if len(gt) != 2 or not alt_indices or gt[-1] >= len(record.alleles):
        raise ValueError("A complete nonreference diploid genotype is required")
    result = []
    for key in CHANNELS:
        counts = _field(call, key)
        if counts is None or len(counts) != len(record.alleles) or sum(counts) <= 0:
            result.extend([math.nan] * len(SUPPORT_NAMES))
            continue
        total = sum(counts)
        least = min(counts[i] for i in alt_indices)
        error = max(abs(counts[i] / total - gt.count(i) / 2) for i in set(gt))
        result.extend([total, least, least / total, error])
    cardinality = len(record.alleles) * (len(record.alleles) + 1) // 2
    genotype_index = gt[1] * (gt[1] + 1) // 2 + gt[0]
    for key in ("GP", "NGP", "BGP"):
        values = _field(call, key)
        if values is None or len(values) != cardinality or sum(values) <= 0:
            result.extend([math.nan] * len(POSTERIOR_NAMES))
        else:
            total = sum(values)
            called = values[genotype_index]
            alternative = max(x for i, x in enumerate(values) if i != genotype_index)
            result.extend([called / total, (called - alternative) / total])
    return result


def eligible_depth(x, minimum):
    depth = np.maximum(np.nan_to_num(np.expm1(x[:, 0]), nan=0.0),
                       np.nan_to_num(np.expm1(x[:, 1]), nan=0.0))
    return np.rint(depth) >= minimum


def model_features(auxiliary, base):
    """Bound counts and encode informative missingness for the learned alternative."""
    x = np.asarray(auxiliary, dtype=float).copy()
    for i in (0, 1, 4, 5):
        x[:, i] = np.log1p(x[:, i])
    x = np.column_stack((x, base))
    return np.column_stack((np.nan_to_num(x, nan=0.0), ~np.isfinite(x)))


def decide(refinement, auxiliary_X, base_X, base_accepted, base_probability, *, base_model):
    """Apply the explicitly requested policy; the reported v44 probability stays intact."""
    version = refinement.get("version")
    if version not in (1, 2) or refinement.get("feature_names") != NAMES:
        raise ValueError("Unsupported indel refinement schema")
    if version == 2 and refinement.get("evidence_view") != "original":
        raise ValueError("Unsupported indel refinement schema")
    result = np.asarray(base_accepted, dtype=bool).copy()
    base = np.asarray(base_X)
    support = np.asarray(auxiliary_X, dtype=float)
    if support.shape != (len(result), len(NAMES)) or base.shape[0] != len(result):
        raise ValueError("Indel feature shape mismatch")
    eligible = eligible_depth(base, refinement["minimum_effective_depth"])
    if refinement["policy"] == "weak_support_consensus":
        # Evaluate each channel independently. A populated channel supporting every ALT vetoes rejection.
        has_coverage = np.zeros(len(result), dtype=bool)
        has_counterevidence = np.zeros(len(result), dtype=bool)
        for offset in (0, 4):
            depth, minimum, fraction = support[:, offset:offset+3].T
            valid = np.isfinite(depth)
            has_coverage |= valid & (depth >= refinement["minimum_channel_depth"])
            has_counterevidence |= valid & ((minimum >= refinement["minimum_alt_molecules"]) |
                                            (fraction >= refinement["minimum_alt_fraction"]))
        ids = np.flatnonzero(eligible & result & has_coverage & ~has_counterevidence)
        if len(ids):
            raw = infer(base_model, base[ids])
            calibration = base_model["calibration"]
            prob = np.interp(raw, calibration["x"], calibration["y"])
            result[ids] = prob >= base_model["thresholds"]["high"]
    elif refinement["policy"] == "trained_allelic_logit":
        if eligible.any():
            x = model_features(support[eligible], base[eligible])
            coef = np.asarray(refinement["coefficients"], dtype=float)
            if coef.shape != (x.shape[1],):
                raise ValueError("Indel model dimensions differ from the feature schema")
            logit = x @ coef + refinement["intercept"]
            # The threshold is selected on calibration regions in logit units.
            result[eligible] = logit >= refinement["cut_logit"]
    else:
        raise ValueError("Unknown indel refinement policy")
    return result
