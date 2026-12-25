"""A byte selects a probability distribution over four base labels."""
from itertools import product

import numpy as np


def create_alphabet(weights=(1/15, 2/15, 4/15, 8/15)):
    """Enumerate the layer choices in the same order as the experiment.

    For example, layers (0, 1, 0, 2) produce (5/15, 2/15, 8/15, 0).
    With the default w41 weights the 4**4 rows are all different.
    """
    if min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError("Layer weights must form a probability distribution.")
    recipes = []
    seen = set()
    for bases in product(range(4), repeat=len(weights)):
        recipe = np.zeros(4)
        for base, weight in zip(bases, weights):
            recipe[base] += weight
        key = tuple(recipe.round(9))
        if key not in seen:
            seen.add(key)
            recipes.append(recipe)
    return np.array(recipes)


W41 = create_alphabet()


def composite_encode(THETA, symbols, r, rng):
    """Independently sample r reads of one word, before channel errors.

    Row t is a read. Column i contains r draws from THETA[symbols[i]].
    Counts can vary from read set to read set.
    """
    probabilities = np.asarray(THETA)[np.asarray(symbols, dtype=int)]
    cutoffs = probabilities.cumsum(axis=1)
    draws = rng.random((r, len(symbols)))
    bases = np.empty(draws.shape, dtype=int)
    for i in range(len(symbols)):
        bases[:, i] = np.searchsorted(cutoffs[i, :-1], draws[:, i], side="left")
    return bases
