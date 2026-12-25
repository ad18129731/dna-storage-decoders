"""Feed a damped extrinsic message back into fixed AGP scores."""
from time import perf_counter
import numpy as np

from agp_to_ldpc.decoder import agp_probabilities
from fast import decode as decode_ldpc


def damp_extrinsic(previous, extrinsic):
    """Normalized geometric mean. None represents a uniform prior."""
    weights = np.sqrt(extrinsic if previous is None else previous * extrinsic)
    return weights / weights.sum(axis=1, keepdims=True)


def combine(agp, feedback):
    weights = agp * feedback
    return weights / weights.sum(axis=1, keepdims=True)


def decode(code, words, score, max_rounds=20, max_iterations=20, observe=None):
    """No APP or pruning. Keep the AGP evidence fixed across all retries."""
    start = perf_counter()
    agp = agp_probabilities(words, score)
    gamma = agp
    feedback = None
    for step in range(max_rounds):
        if step:
            start = perf_counter()
            # Only the LDPC check-to-variable messages enter this update.
            feedback = damp_extrinsic(feedback, extrinsic)
            gamma = combine(agp, feedback)

        mid = perf_counter()
        guess, ok, iters, extrinsic = decode_ldpc(code, gamma, max_iterations)
        end = perf_counter()
        if observe is not None:
            observe(step+1, gamma, guess, ok, iters, mid-start, end-mid)
        if ok:
            break
    return guess, ok, step+1
