"""Use all AGP soft symbol estimates directly as channel evidence."""
import numpy as np
from time import perf_counter
from fast import decode as ldpc_decode


def agp_probabilities(words, score):
    # Each word yields 128 rows of 256 negative log probabilities.
    # Word order matches the order of symbols in the LDPC codeword.
    cost = np.vstack([score(reads) for reads in words])
    return np.exp(-cost)


def bypass_app(code, words, score, max_iterations=20):
    start = perf_counter()
    probabilities = agp_probabilities(words, score)
    mid = perf_counter()
    decoded, parity, iterations, _ = ldpc_decode(code, probabilities, max_iterations)
    stop = perf_counter()
    return decoded, parity, iterations, probabilities, mid - start, stop - mid
