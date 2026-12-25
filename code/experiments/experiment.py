"""Compare four length-only coordinate models. No sequence decoding."""
from time import perf_counter
import numpy as np
from channel_sim import channel_params
from composite_alphabet import composite_encode, create_alphabet, get_weights

N = 128
WORDS = 256
W41 = create_alphabet(get_weights("w41"))
assert np.array_equal(W41.argmax(1), np.arange(256) % 4)
BASE = np.eye(4)
def transmit(symbols, depth, cp, rng):
    """Sample bounded drift across reads and save the hidden path for scoring."""
    x = composite_encode(W41, symbols, depth, rng)
    drift = np.zeros(depth, dtype=int)
    path = np.empty_like(x)
    for i in range(len(symbols)):
        u = rng.random(depth)
        delete = (u < cp['p_del']) & (drift > cp['Dmin'])
        duplicate = (u >= cp['p_del']) & (u < cp['p_del'] + cp['p_ins']) & (drift < cp['Dmax'])
        drift += duplicate.astype(int) - delete
        path[:, i] = drift

    copies = 1 + np.diff(path, prepend=0, axis=1)
    letters = np.repeat(x.ravel(), copies.ravel())
    cdf = cp['p_sub'].T.cumsum(axis=1)
    observed = (rng.random((len(letters), 1)) >= cdf[letters, :-1]).sum(axis=1)
    reads = np.split(observed, copies.sum(axis=1).cumsum()[:-1])
    return reads


def transition_powers(cp, n):
    """Offline Markov chain indexed only by channel parameters and length."""
    states = np.arange(cp['Dmin'], cp['Dmax']+1)
    step = np.zeros((len(states), len(states)))
    for k in range(len(states)):
        if k > 0:
            step[k, k-1] = cp['p_del']
        if k+1 < len(states):
            step[k, k+1] = cp['p_ins']
        step[k, k] = 1-step[k].sum()
    return states, np.stack([np.linalg.matrix_power(step, i) for i in range(n+1)])


def exact_weights(n, length, states, powers):
    """Expected emission locations given length. Each emitted copy casts a vote.
    The bridge probability of transition d -> e at i is
    T^i[0,d] T[d,e] T''^(n-i-1)[e,tail] / T''^n[0,tail].
    """
    zero = -states[0]
    tail = zero + length - n
    out = np.zeros((n, length))
    for k, d in enumerate(states):
        for change in (0, 1):  # deleted inputs contribute no base
            e = k + change
            if e >= len(states):
                continue
            prob = (powers[:-1, zero, k] * powers[1, k, e] *
                    powers[-2::-1, e, tail] / powers[n, zero, tail])
            for offset in range(1+change):
                i = np.arange(n)
                j = i + d + offset
                ok = (j >= 0) & (j < length)
                out[i[ok], j[ok]] += prob[ok]
    # Every received base originates at exactly one input.
    np.testing.assert_allclose(out.sum(0), 1, atol=1e-10)
    return out


def tables(cp, n=N):
    states, powers = transition_powers(cp, n)
    pi, pd = cp['p_ins'], cp['p_del']
    i = np.arange(n)
    variance = (pi+pd-(pi-pd)**2)*i*(1-i/n)
    lookup = {}
    for tail in states:
        length = n + tail
        center = i * length/n
        nearest = np.minimum(np.floor(center+.5).astype(int), length-1)
        dist = np.arange(length)[None,:] - center[:,None]
        gaussian = np.exp(-.5*dist**2/np.maximum(variance[:,None], 1e-12))
        gaussian /= gaussian.sum(1, keepdims=True)
        lookup[length] = nearest, gaussian, exact_weights(n, length, states, powers)
    return lookup



