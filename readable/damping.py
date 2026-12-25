"""LDPC feedback and the geometric damping used on retries."""
import numpy as np


def normalize(rows):
    return rows / rows.sum(axis=1, keepdims=True)


def ldpc_feedback(likelihood, extrinsic, rule="posterior"):
    """Recover the LDPC posterior, or select the historical extrinsic rule."""
    if rule == "posterior":
        # Use the same likelihood floor as the LDPC variable nodes.
        return normalize(np.maximum(likelihood, 1e-12) * extrinsic)
    if rule == "extrinsic":
        return extrinsic
    raise ValueError("feedback must be 'posterior' or 'extrinsic'")


def damp(previous, new):
    """Equal log weights. On the first retry the old prior is uniform.

    previous is the full feedback distribution, before any AGP restriction.
    """
    return normalize(np.sqrt(previous * new))
