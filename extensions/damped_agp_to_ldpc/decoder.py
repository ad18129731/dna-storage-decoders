"""D-AGP's posterior feedback, with a fixed AGP estimate in place of APP."""
from time import perf_counter
import numpy as np

from agp_to_ldpc.decoder import agp_probabilities
from fast import decode as decode_ldpc
from posterior_suite.run import update as damp_posterior


def combine(agp, feedback):
    weighted = agp * feedback
    return weighted / weighted.sum(axis=1, keepdims=True)


def decode(code, words, score, max_rounds=20, max_iterations=20, observe=None):
    """No APP or symbol pruning. Only parity and the round limit can stop decoding."""
    start = perf_counter()
    agp = agp_probabilities(words, score)
    gamma = agp
    feedback = None
    for step in range(max_rounds):
        if step:
            start = perf_counter()
            # Use the same geometric half-weight update as D-AGP.
            feedback = damp_posterior(gamma, extrinsic, feedback, True)
            gamma = combine(agp, feedback)

        mid = perf_counter()
        guess, ok, iters, extrinsic = decode_ldpc(code, gamma, max_iterations)
        end = perf_counter()
        if observe is not None:
            observe(step+1, gamma, guess, ok, iters, mid-start, end-mid)
        if ok:
            break
    return guess, ok, step+1
