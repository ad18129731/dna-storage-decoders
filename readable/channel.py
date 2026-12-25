"""CH-1, the bounded-drift insertion, deletion and substitution channel."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Channel:
    p_ins: float
    p_del: float
    Dmin: int
    Dmax: int
    p_sub: np.ndarray  # [observed base, written base]


def channel_1(alpha, n=128):
    """Scale the CH-1 error probabilities and compute drift bounds for n inputs."""
    if not 0 <= alpha <= 1 / 0.057:
        raise ValueError("Invalid error scale for CH-1.")
    insertion = 0.017 * alpha
    deletion = 0.040 * alpha
    s = 0.043 * alpha
    # Each printed row gives the possible outputs of a written base.
    output_given_input = np.array([
        [1-s, s/2,   0,   s/2],
        [s/5, 1-s,   s/5, 3*s/5],
        [0,   s/2,   1-s, s/2],
        [s/5, 3*s/5, s/5, 1-s],
    ])
    return Channel(insertion, deletion, -int(np.ceil(2*n*deletion)),
                   int(np.ceil(2*n*insertion)), output_given_input.T)


def simulate_channel(bases, channel, rng):
    """Turn an r by n base matrix into r variable-length received reads.

    Drift is the output length so far minus the number of inputs consumed.
    Choose events in position order, then substitutions in read order to
    reproduce the original random-number stream exactly.
    """
    r, n = bases.shape
    drift = np.zeros(r, dtype=int)
    copies = np.ones((r, n), dtype=int)
    for i in range(n):
        u = rng.random(r)
        delete = (u < channel.p_del) & (drift > channel.Dmin)
        duplicate = ((u >= channel.p_del) & (u < channel.p_del + channel.p_ins)
                     & (drift < channel.Dmax))
        # A move blocked by a drift bound emits one copy.
        copies[delete, i] = 0
        copies[duplicate, i] = 2
        drift += copies[:, i] - 1

    cutoffs = channel.p_sub.T.cumsum(axis=1)
    reads = []
    for row, counts in zip(bases, copies):
        emitted = np.repeat(row, counts)
        # Two copies of one input undergo independent substitutions.
        u = rng.random((len(emitted), 1))
        observed = (u >= cutoffs[emitted, :-1]).sum(axis=1)
        reads.append(observed)
    return reads
