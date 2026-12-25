"""D-AGP (pruned, damped retries)."""
from ..agp import prune, restore_tail
from ..block import Result, app_likelihoods, initial_prior
from ..damping import damp, ldpc_feedback
from ..ldpc_gf256 import ldpc_decode


def decode(words, channel, code, screen, *, feedback="posterior", max_rounds=20, max_iter=20):
    """Decode one received block. Only the simulator knows the sent symbols."""
    prior = initial_prior(code, words, max_rounds, max_iter, feedback)
    scores = screen.score_block(words)
    total_iterations = 0
    for round_number in range(1, max_rounds + 1):
        restricted = prune(scores, prior, screen.cutoff)
        likelihood = app_likelihoods(words, channel, restricted)
        likelihood = restore_tail(likelihood, restricted)

        guess, ok, iterations, extrinsic = ldpc_decode(code, likelihood, max_iter)
        total_iterations += iterations
        if ok or round_number == max_rounds:
            return Result(guess, ok, round_number, total_iterations)

        new = ldpc_feedback(likelihood, extrinsic, feedback)
        prior = damp(prior, new)
