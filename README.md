# Decoding noisy DNA storage reads

**Can a decoder check fewer candidate symbols without losing accuracy?** In this simulation, each position encodes one of 256 possible mixtures of DNA bases. Repeated reads give noisy evidence about the mixture. An insertion or deletion also shifts where the next observation belongs.

The experiment separates two decisions. **Pruning** narrows the set of candidates that receive a full probability calculation. **Damping** limits how strongly the error-correcting decoder can change the next round's beliefs. The [four short receiver loops](readable/decoders/) show exactly where those decisions enter.

## What happened on the same 100 blocks?

At 100 reads and error scale α = 1.30, pruning alone failed on 77 blocks. Adding damping brought that count down to 14. Damping also helped when the decoder kept every candidate.

| Method | Failed blocks out of 100 | Mean seconds per block |
| --- | ---: | ---: |
| Full APP | 34 | 9.51 |
| D-APP | 19 | 6.01 |
| AGP | 77 | 7.41 |
| D-AGP | 14 | 3.18 |

D-AGP recovered 11 blocks that D-APP missed and lost six that D-APP recovered. The exact paired McNemar test gives **p = 0.3323**. The timing difference is substantial in this run, but the evidence for improved reliability over D-APP is inconclusive. This illustrative condition was selected after inspecting results. All reads are simulated.

## Reproduce the comparison

Run `python3 compare.py` from the repository root. It uses only the standard library, checks the [400 observations](example.csv) for matched block IDs and computes the paired test. The [full summary](comparison.csv) covers 59 local posterior conditions and seven remote extrinsic conditions. Compare times within a study because machines and feedback rules differ.

## Read the algorithms

Start with the [D-AGP loop](readable/decoders/dagp.py), then inspect [candidate selection](readable/agp.py) and [feedback damping](readable/damping.py). The [walkthrough](readable/README.md) follows a block through the complete reference implementation. The baseline implementation draws on Levs-Soldiers revision `863a563c28979f8fc0608424e3c0d8030f5329b1`. AI assistance was used to organize this release and write the paired comparison script.

## Run all four receivers

With Python 3.12, run these commands in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m readable.demo
python -m unittest discover -s tests
```

The demo sends the same small simulated block to each receiver. It illustrates the algorithm. The recorded experiments used 2,048 symbols per block.

## Research code

- [Experiment drivers and audits](code/experiments/) and [optimized implementations](code/optimized/) preserve the original study scripts. Some require native builds, machine-specific libraries, input matrices or intermediate checkpoints outside this source release.
- [Channel mismatch](extensions/channel_mismatch/) asks what happens when the decoder assumes the wrong error probabilities.
- [Cutoff selection](extensions/cutoff_lab/) and [feedback strength](extensions/beta_sweep/) explore how sensitive the results are to tuning. These scripts are works in progress.
