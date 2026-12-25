"""Run the four decoders on exactly the same received block."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .agp import calibrate
from .block import sample_block
from .channel import channel_1
from .decoders import app, dapp, agp, dagp
from .ldpc_gf256 import make_ldpc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["app", "dapp", "agp", "dagp", "all"], default="all")
    parser.add_argument("--study", action="store_true", help="Use the slow 2048-symbol study dimensions.")
    parser.add_argument("--depth", type=int, help="Reads per word, default 55 or 100 in study mode.")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--feedback", choices=["posterior", "extrinsic"], default="posterior")
    parser.add_argument("--rounds", type=int, help="Outer limit, default 3 or 20 in study mode.")
    parser.add_argument("--iterations", type=int, help="LDPC limit per round, default 10 or 20 in study mode.")
    args = parser.parse_args()

    N, M, n = (2048, 768, 128) if args.study else (16, 6, 8)
    depth = args.depth if args.depth is not None else (100 if args.study else 55)
    rounds = args.rounds if args.rounds is not None else (20 if args.study else 3)
    iterations = args.iterations if args.iterations is not None else (20 if args.study else 10)
    if min(depth, rounds, iterations) <= 0 or args.index < 0:
        parser.error("Depth and limits must be positive. Index must be nonnegative.")
    channel = channel_1(args.alpha, n)
    # Use the saved matrix if available. Otherwise generate it outside the
    # results directory, so a demo never modifies the reference data.
    cache = Path(__file__).resolve().parents[1] / "results/inputs/cache"
    with TemporaryDirectory() as tmp:
        matrix = cache / f"ldpc_N{N}_M{M}_dv2_s0.npz"
        code = make_ldpc(N, M, seed=0, cache_dir=cache if matrix.is_file() else tmp)
    seed = [481203, round(100 * args.alpha), args.index]
    if depth != 100:
        seed.append(depth)
    sent, words = sample_block(code, channel, n, depth, np.random.default_rng(seed))
    print(f"N={N}  M={M}  n={n}  reads={depth}  alpha={args.alpha}  feedback={args.feedback}")
    if args.method in ("agp", "dagp", "all"):
        screen = calibrate(channel, n, depth, args.alpha)
        print(f"Independent 97th percentile cutoff = {screen.cutoff:.6f}")

    methods = {"app": app, "dapp": dapp, "agp": agp, "dagp": dagp}
    print("method  rounds  LDPC steps  parity  wrong symbols  seconds")
    for name, decode in methods.items():
        if args.method not in (name, "all"):
            continue
        extra = {"screen": screen} if name in ("agp", "dagp") else {}
        start = perf_counter()
        result = decode(words, channel, code, feedback=args.feedback,
                        max_rounds=rounds, max_iter=iterations, **extra)
        elapsed = perf_counter() - start
        errors = np.count_nonzero(result.symbols != sent)
        parity = "pass" if result.parity_ok else "fail"
        print(f"{name:6} {result.rounds:7} {result.ldpc_iterations:11} {parity:>7}"
              f" {errors:14} {elapsed:8.3f}", flush=True)


if __name__ == "__main__":
    main()
