"""Identity-free geometry utilities. Angles in radians; distances in angstroms."""
import numpy as np
from scipy.spatial import cKDTree

ROLES = ('N', 'CA', 'C', 'O', 'CB')


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError('Degenerate coordinate frame')
    return v / norm


def beta(n, ca, c):
    # Standard L-amino-acid pseudo-CB construction, applied to EVERY residue.
    b, d = ca - n, c - ca
    v = -.58273431 * np.cross(b, d) + .56802827 * b - .54067466 * d
    return ca + 1.53 * unit(v)


def angle(a, b, c):
    return np.arccos(np.clip(np.sum(unit(a-b) * unit(c-b), axis=-1), -1., 1.))


def torsion(a, b, c, d):
    axis = unit(c-b)
    v, w = a-b, d-c
    v = v - np.sum(v*axis, axis=-1, keepdims=True)*axis
    w = w - np.sum(w*axis, axis=-1, keepdims=True)*axis
    valid = (np.linalg.norm(v, axis=-1)>1e-7) & (np.linalg.norm(w, axis=-1)>1e-7)
    phi = np.arctan2(np.sum(np.cross(axis, v)*w, axis=-1), np.sum(v*w, axis=-1))
    return phi, valid


def candidate_pairs(xyz, ca_cutoff=8., cb_cutoff=6.):
    pairs = cKDTree(xyz[:, 1]).query_pairs(ca_cutoff, output_type='ndarray')
    pairs = pairs.reshape(-1, 2)
    if len(pairs):
        pairs = pairs[np.linalg.norm(xyz[pairs[:, 0], 4]-xyz[pairs[:, 1], 4], axis=1)<=cb_cutoff]
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return pairs.astype(np.int64)
