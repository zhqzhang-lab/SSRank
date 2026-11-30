"""Epoch-wise sampling; never subsample development/test candidate rankings."""
import numpy as np


def sample_training_pairs(labels, *, negative_ratio=5, seed=42, epoch=0,
                          protein_index=0, geometry=None, mining_scores=None,
                          allow_no_positive=False, no_positive_budget=16):
    """Keep all positives; draw <= ratio*Npos assumed negatives without replacement.

    50% random; 50% geometry-matched to positives when geometry is supplied.
    Up to 20% can instead come from high model scores after warmup. These are
    unlabeled candidates, not confirmed experimental negatives.
    geometry: [N, 2], CA-CA and CB-CB distances. mining_scores: [N].
    The caller explicitly decides when mining begins; this module never reads
    held-out scores. seed is reproducible across separate Python processes.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError('labels must be a one-dimensional binary vector')
    if negative_ratio < 0: raise ValueError('negative_ratio must be nonnegative')
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, protein_index]))
    positive = np.flatnonzero(labels == 1); negative = np.flatnonzero(labels == 0)
    if not len(positive) and not allow_no_positive:
        return np.empty(0, np.int64)
    budget = min(len(negative), int(np.ceil(negative_ratio*len(positive))) if len(positive) else no_positive_budget)
    chosen = []
    if mining_scores is not None and len(positive) and budget:
        scores = np.asarray(mining_scores)
        if scores.shape != labels.shape or not np.isfinite(scores).all():
            raise ValueError('Invalid mining_scores')
        count = int(.2*budget)
        # Draw from a pool, avoiding the same few extreme scores every epoch.
        pool = negative[np.argsort(scores[negative])[::-1][:max(count, 5*count)]]
        if count: chosen.extend(rng.choice(pool, count, replace=False).tolist())
    if geometry is not None and len(positive) and budget:
        geom = np.asarray(geometry)
        if geom.shape != (len(labels), 2) or not np.isfinite(geom).all():
            raise ValueError('geometry must contain finite [CA distance, CB distance]')
        remain = np.setdiff1d(negative, chosen)
        # Distance to the closest positive in 2D distance space, chunked.
        near = np.empty(len(remain))
        for start in range(0, len(remain), 4096):
            block = geom[remain[start:start+4096]]
            near[start:start+len(block)] = np.min(np.sum((block[:,None]-geom[positive][None])**2,axis=2),axis=1)
        count = min(int(.5*budget), budget-len(chosen), len(remain))
        pool = remain[np.argsort(near)[:max(count, min(len(remain), 5*count))]]
        if count: chosen.extend(rng.choice(pool, count, replace=False).tolist())
    remain = np.setdiff1d(negative, chosen)
    count = budget-len(chosen)
    if count: chosen.extend(rng.choice(remain, count, replace=False).tolist())
    return rng.permutation(np.concatenate([positive, np.asarray(chosen, np.int64)]))
