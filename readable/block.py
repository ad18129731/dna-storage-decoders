"""Interface between the word-level channel and the block-level LDPC code."""
from dataclasses import dataclass

import numpy as np

from .app import app_calc
from .channel import simulate_channel
from .composite import W41, composite_encode
from .ldpc_gf256 import ldpc_encode


@dataclass
class Result:
    symbols: np.ndarray
    parity_ok: bool
    rounds: int
    ldpc_iterations: int  # total over all rounds


def sample_block(code, channel, word_length, depth, rng):
    """Generate one codeword and one matched observation for every decoder."""
    information = rng.integers(256, size=int(code["K"]))
    sent = ldpc_encode(code, information)
    words = []
    for symbols in sent.reshape(-1, word_length):
        bases = composite_encode(W41, symbols, depth, rng)
        words.append(simulate_channel(bases, channel, rng))
    return sent, words


def initial_prior(code, words, max_rounds, max_iter, feedback):
    if not words or int(code["N"]) % len(words):
        raise ValueError("The block must split into equal-length input words.")
    if min(max_rounds, max_iter) < 1 or feedback not in ("posterior", "extrinsic"):
        raise ValueError("Use positive limits and a posterior or extrinsic feedback rule.")
    return np.full((int(code["N"]), 256), 1/256)


def app_likelihoods(words, channel, prior):
    """Run APP independently on each word, then restore LDPC symbol order."""
    priors = np.split(prior, len(words))
    messages = []
    for reads, word_prior in zip(words, priors):
        likelihood = app_calc(reads, W41, word_prior, channel.p_ins, channel.p_del,
                              channel.Dmin, channel.Dmax, channel.p_sub)
        messages.append(likelihood)
    return np.vstack(messages)
