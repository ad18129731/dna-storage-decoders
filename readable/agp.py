"""Adaptive geometric pruning (AGP) before the APP passes."""
from dataclasses import dataclass

import numpy as np

from .channel import simulate_channel
from .composite import W41, composite_encode


def origin_weights(channel, n):
    """Return weights[length][i, j] = P(input i emitted output j | length).

    Condition the drift chain on its two known endpoints, 0 and length - n.
    A deletion casts no vote. A duplication contributes to both outputs.
    """
    states = list(range(channel.Dmin, channel.Dmax + 1))
    zero = states.index(0)
    T = np.zeros((len(states), len(states)))
    for a, d in enumerate(states):
        if d > channel.Dmin:
            T[a, a-1] = channel.p_del
        if d < channel.Dmax:
            T[a, a+1] = channel.p_ins
        T[a, a] = 1 - T[a].sum()

    powers = [np.linalg.matrix_power(T, i) for i in range(n + 1)]
    weights = {}
    for end, tail in enumerate(states):
        length = n + tail
        probability = powers[n][zero, end]
        if probability == 0:
            continue
        W = np.zeros((n, length))
        for i in range(n):
            for a, d in enumerate(states):
                for b in (a, a + 1):  # stay, duplicate
                    if b == len(states):
                        continue
                    before = powers[i][zero, a]
                    after = powers[n-i-1][b, end]
                    vote = before * T[a, b] * after / probability
                    for j in range(i + d, i + d + 1 + (b - a)):
                        if 0 <= j < length:
                            W[i, j] += vote
        # Each received base came from exactly one input.
        weights[length] = W / W.sum(axis=0)
    return weights


def negative_log_probabilities(cost):
    """Normalize exp(-cost) over candidate symbols, returning negative logs."""
    shifted = cost - cost.min(axis=1, keepdims=True)
    return shifted + np.log(np.exp(-shifted).sum(axis=1, keepdims=True))


def geometric_scores(reads, weights, recipes, ridge=4.0):
    """Estimate a base distribution at each input and score the 256 recipes.

    recipes[c] is the expected distribution AFTER substitutions. A smaller
    score means the observed bases better support candidate symbol c.
    """
    n = next(iter(weights.values())).shape[0]
    baseline = recipes.mean(axis=0)
    # Reads of a given length use the same origin probabilities.
    histograms = {}
    for read in reads:
        length = len(read)
        if length not in histograms:
            histograms[length] = np.zeros((length, 4))
        histograms[length][np.arange(length), read] += 1

    gram = np.zeros((n, n))
    rhs = np.zeros((n, 4))
    for length, counts in histograms.items():
        if length == 0:
            continue
        W = weights[length]
        depth = counts[0].sum()
        gram += depth * (W @ W.T)
        rhs += W @ (counts - depth * baseline)

    # Ridge regression shrinks each estimate towards the average recipe.
    inverse = np.linalg.inv(gram + ridge * np.eye(n))
    estimate = inverse @ rhs
    gain = 1 - ridge * inverse.diagonal()
    variance = recipes.var(axis=0).mean() * gain * (1 - gain)
    cost = np.zeros((n, len(recipes)))
    for i in range(n):
        if variance[i] > 0:
            predicted = gain[i] * (recipes - baseline)
            difference = estimate[i] - predicted
            squared_distance = (difference ** 2).sum(axis=1)
            cost[i] = squared_distance / (2 * variance[i])
    return negative_log_probabilities(cost)


@dataclass
class Screen:
    """Read-only inputs shared by AGP and D-AGP for one channel condition."""
    weights: dict
    recipes: np.ndarray
    cutoff: float

    def score_block(self, words):
        return np.vstack([geometric_scores(y, self.weights, self.recipes) for y in words])


def calibrate(channel, n, depth, alpha, quantile=0.97, training_words=48):
    """Fit the cutoff on independent words with the experiment's training seed."""
    weights = origin_weights(channel, n)
    recipes = W41 @ channel.p_sub.T
    rng = np.random.default_rng([70311, depth, round(100 * alpha)])
    true_scores = []
    for _ in range(training_words):
        symbols = rng.integers(256, size=n)
        bases = composite_encode(W41, symbols, depth, rng)
        reads = simulate_channel(bases, channel, rng)
        scores = geometric_scores(reads, weights, recipes)
        true_scores.extend(scores[np.arange(n), symbols])
    return Screen(weights, recipes, float(np.quantile(true_scores, quantile)))


def prune(scores, prior, cutoff):
    """Rerank candidates with feedback. Only the prior goes into APP.

    Scores come from the reads and stay fixed across rounds. Always keep
    the best candidate, even when every score exceeds the cutoff.
    """
    updated = negative_log_probabilities(scores - np.log(prior))
    best = updated.min(axis=1, keepdims=True)
    keep = updated <= np.maximum(cutoff, best)
    restricted = prior * keep
    return restricted / restricted.sum(axis=1, keepdims=True)


def restore_tail(likelihood, restricted_prior):
    """Reserve 1% of mass for excluded symbols where pruning occurred."""
    result = likelihood.copy()
    for i, prior in enumerate(restricted_prior):
        omitted = prior == 0
        if omitted.any():
            result[i, ~omitted] *= 0.99
            result[i, omitted] = 0.01 / omitted.sum()
    return result
