"""Run from the repository root with python -m unittest discover -s tests."""
import importlib.util
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from readable.agp import calibrate, prune, restore_tail
from readable.app import app_calc
from readable.block import sample_block, app_likelihoods
from readable.channel import channel_1, simulate_channel
from readable.composite import W41, composite_encode
from readable.damping import damp, ldpc_feedback
from readable.decoders import app, dapp, agp, dagp
from readable.ldpc_gf256 import ldpc_check, ldpc_decode, make_ldpc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/experiments"))
sys.path.insert(0, str(ROOT / "code/optimized"))
import app_calc as vectorized
import experiment
import study

spec = importlib.util.spec_from_file_location("original", ROOT / "code/history/app_calc.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class Components(unittest.TestCase):
    def test_channel_matches_random_stream(self):
        np.testing.assert_array_equal(W41, experiment.W41)
        for scale in (0.0, 0.6, 1.05, 1.35):
            params = experiment.channel_params(1, scale, 128)
            channel = channel_1(scale)
            for key in ("p_ins", "p_del", "Dmin", "Dmax", "p_sub"):
                np.testing.assert_array_equal(getattr(channel, key), params[key])
            symbols = np.arange(128)
            expected = experiment.transmit(symbols, 50, params, np.random.default_rng(23))
            rng = np.random.default_rng(23)
            bases = composite_encode(W41, symbols, 50, rng)
            received = simulate_channel(bases, channel, rng)
            for read, reference in zip(received, expected, strict=True):
                np.testing.assert_array_equal(read, reference)

    def test_original_posterior_and_outbound_likelihood(self):
        recipes = np.array([[.1, .2, .3, .4], [.4, .2, .2, .2], [.2, .4, .3, .1]])
        prior = np.array([[.6, .3, .1], [.1, .4, .5], [.2, .5, .3]])
        reads = [[0, 2], [0, 1, 2], [2, 1, 1, 0]]
        args = (reads, recipes, prior, .05, .1, -1, 1, channel_1(1, 3).p_sub)
        np.testing.assert_allclose(app_calc(*args, include_prior=True), original.app_calc(*args),
                                   atol=1e-12)
        np.testing.assert_allclose(app_calc(*args), vectorized.app_calc(*args), atol=1e-12)

    def test_single_read_zero_drift_and_impossible_tail(self):
        prior = np.full((2, 4), 1/4)
        np.testing.assert_array_equal(app_calc([[1, 3]], np.eye(4), prior, 0, 0, 0, 0),
                                      np.eye(4)[[1, 3]])
        with self.assertRaises(ValueError):
            app_calc([[1, 3, 2]], np.eye(4), prior, 0, 0, 0, 0)

    def test_pruning_total_mass_and_ties(self):
        scores = np.array([[3., 1., 1.], [1., 1., 1.]])
        restricted = prune(scores, np.full((2, 3), 1/3), 0.1)
        np.testing.assert_allclose(restricted, [[0, .5, .5], [1/3]*3])
        result = restore_tail(restricted, restricted)
        np.testing.assert_allclose(result, [[.01, .495, .495], [1/3]*3])

    def test_posterior_and_unmasked_damping(self):
        g = np.array([[0., .8, .2]])
        ext = np.array([[.2, .7, .1]])
        prior = np.array([[.5, .25, .25]])
        np.testing.assert_array_equal(ldpc_feedback(g, ext, "extrinsic"), ext)
        post = ldpc_feedback(g, ext)
        truth = np.array([[2e-13, .56, .02]])
        np.testing.assert_allclose(post, truth / truth.sum())
        mean = np.sqrt(prior * truth)
        np.testing.assert_allclose(damp(prior, post), mean / mean.sum())

    def test_full_length_calibration_and_scores(self):
        channel = channel_1(1, 128)
        screen = calibrate(channel, 128, 60, 1.)
        cp, score, cuts = study.setup(1., 60)
        self.assertAlmostEqual(screen.cutoff, cuts["agp"], places=10)
        reads = experiment.transmit(np.arange(128), 60, cp, np.random.default_rng(12))
        actual = screen.score_block([reads])
        np.testing.assert_allclose(actual, score(reads), atol=1e-10, rtol=0)
        prior = np.full((128, 256), 1/256)
        np.testing.assert_array_equal(prune(actual, prior, screen.cutoff) > 0,
                                      study.keep(score(reads), cuts["agp"]))


def reference_loop(words, code, channel, scores, cut, screened, damped, feedback):
    """Use the archived NumPy APP and the original experiment update equations."""
    prior = np.full((16, 256), 1/256)
    total = 0
    history = []
    for rd in range(1, 4):
        p = prior.copy()
        if screened:
            cost = scores
            if rd > 1:
                cost = scores - np.log(prior)
                cost = cost + np.logaddexp.reduce(-cost, axis=1, keepdims=True)
            p *= study.keep(cost, cut)
            p /= p.sum(axis=1, keepdims=True)
        history.append(p.copy())
        gamma = np.vstack([
            vectorized.app_calc(y, W41, q, channel.p_ins, channel.p_del,
                                channel.Dmin, channel.Dmax, channel.p_sub)
            for y, q in zip(words, np.split(p, 2))
        ])
        if screened:
            gamma[p == 0] = 0
            gamma /= gamma.sum(axis=1, keepdims=True)
            n = (p == 0).sum(axis=1, keepdims=True)
            gamma = np.where(p == 0, .01 / np.maximum(n, 1), gamma * np.where(n, .99, 1.))
        guess, ok, it, ext = study.ldpc_decode(code, gamma, 3)
        total += it
        if ok:
            break
        update = ext if feedback == "extrinsic" else np.maximum(gamma, 1e-12) * ext
        prior = np.sqrt(prior * update) if damped else update
        prior /= prior.sum(axis=1, keepdims=True)
    return guess, ok, rd, total, history


class Receivers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            cls.code = make_ldpc(16, 6, seed=0, cache_dir=tmp)
        cls.channel = channel_1(1., 8)

    def test_all_receivers_across_retries(self):
        sent, words = sample_block(self.code, self.channel, 8, 40, np.random.default_rng(0))
        self.assertTrue(ldpc_check(self.code, sent))
        screen = calibrate(self.channel, 8, 40, 1.)
        scores = screen.score_block(words)
        for decoder in (app, dapp, agp, dagp):
            for rule in ("posterior", "extrinsic"):
                with self.subTest(decoder=decoder.__module__, feedback=rule):
                    screened = decoder in (agp, dagp)
                    damped = decoder in (dapp, dagp)
                    expected = reference_loop(words, self.code, self.channel, scores,
                                              screen.cutoff, screened, damped, rule)
                    extras = {"screen": screen} if screened else {}
                    with patch(decoder.__module__ + ".app_likelihoods", wraps=app_likelihoods) as calls:
                        result = decoder(words, self.channel, self.code, feedback=rule,
                                         max_rounds=3, max_iter=3, **extras)
                    for call, prior in zip(calls.call_args_list, expected[4], strict=True):
                        np.testing.assert_allclose(call.args[2], prior, rtol=1e-7, atol=1e-10)
                    np.testing.assert_array_equal(result.symbols, expected[0])
                    self.assertEqual((result.parity_ok, result.rounds, result.ldpc_iterations),
                                     expected[1:4])
                    self.assertGreater(result.rounds, 1)

    def test_parity_stops_successful_first_round(self):
        channel = channel_1(0., 8)
        sent, words = sample_block(self.code, channel, 8, 180, np.random.default_rng(7))
        result = app(words, channel, self.code)
        self.assertTrue(result.parity_ok)
        self.assertEqual(result.rounds, 1)
        np.testing.assert_array_equal(result.symbols, sent)
        guess, ok, it, _ = ldpc_decode(self.code, np.eye(256)[sent])
        self.assertTrue(ok)
        self.assertEqual(it, 1)
        np.testing.assert_array_equal(guess, sent)
