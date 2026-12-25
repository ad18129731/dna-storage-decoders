"""Plain NumPy version of the two weighted fits, independent of the fast assembly."""
import numpy as np


def weighted_fit(A, counts, mean_recipe, penalty, *, per_base):
    """Estimate base probabilities after substitutions for one word.

    A[j, i] is the probability that input i generated observation bin j.
    counts[j] contains the four observed counts in that bin. Bins are
    pairs of read length and received coordinate. mean_recipe is a row
    of four probabilities averaged over the substitution-adjusted alphabet.
    """
    n = A.shape[1]
    depth = counts.sum(axis=1, keepdims=True)
    observed = counts / depth
    centered = observed - mean_recipe

    # Estimate the covariance once, using one mean-recipe pseudocount.
    votes = A.T @ counts + mean_recipe
    pilot = A @ (votes / votes.sum(axis=1, keepdims=True))

    def regress(weights, target):
        gram = A.T @ (weights * A)
        rhs = A.T @ (weights * target)
        return np.linalg.solve(gram + penalty * np.eye(n), rhs)

    # Constants put the two weight scales on equal footing at uniform p.
    if per_base:
        change = np.empty((n, 4))
        for k in range(4):
            weights = 0.25 * depth / pilot[:, [k]]
            change[:, [k]] = regress(weights, centered[:, [k]])
    else:
        trace = 1 - (pilot ** 2).sum(axis=1, keepdims=True)
        weights = 0.75 * depth / (trace + 1e-8)
        change = regress(weights, centered)

    estimates = np.maximum(mean_recipe + change, 0)
    totals = estimates.sum(axis=1, keepdims=True)
    result = np.broadcast_to(mean_recipe, estimates.shape).copy()
    return np.divide(estimates, totals, out=result, where=totals > 0)
