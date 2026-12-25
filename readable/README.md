# Read the receiver one step at a time

Start with [Full APP](decoders/app.py). Each outer round runs APP once per received word, joins those messages in codeword order, calls LDPC once and checks parity. If parity fails, the next round starts with a new prior. The other files change only selection or feedback, so you can compare them side by side.

## Follow one block

1. [block.py](block.py) draws information symbols, calls `ldpc_encode`, and splits the codeword into words. Only the caller keeps the transmitted symbols for evaluation.
2. [composite.py](composite.py) constructs the `w41` alphabet. Four ordered layers have weights 1, 2, 4 and 8 divided by 15. Layer choices (0, 1, 0, 2) give base probabilities (5/15, 2/15, 8/15, 0). Each read draws independently.
3. [channel.py](channel.py) simulates CH-1. A deletion emits zero bases, a normal step emits one, and an insertion copies the input twice before independent substitutions. Drift equals outputs so far minus inputs consumed. The substitution matrix uses `p_sub[observed, written]`.
4. [app.py](app.py) computes soft messages for **one word**. [block.py](block.py) stacks them for the entire LDPC block.
5. [ldpc_gf256.py](ldpc_gf256.py) is the study's original Python FFT sum-product implementation. Start at `ldpc_decode`. It permutes each edge by its GF(256) coefficient, applies the Walsh–Hadamard transform for XOR convolution, combines all other edges at a check, and transforms back. It returns hard decisions, the syndrome check, the iteration count and the extrinsic message.
6. [damping.py](damping.py) builds posterior or extrinsic feedback. [D-APP](decoders/dapp.py) adds one call to `damp`. [AGP](decoders/agp.py) inserts selection and tail restoration. [D-AGP](decoders/dagp.py) combines both changes.

## Match the original APP

The [unchanged function](../code/history/app_calc.py) comes from `Levs-Soldiers` revision `863a563c28979f8fc0608424e3c0d8030f5329b1`. The [readable version](app.py) keeps its positional arguments, message names and three passes. It treats the four base values together inside `phi_prob`, rescales messages and sums logs in the final product. The inner sums still iterate over positions, reads and legal drift transitions.

| Quantity | Meaning |
|---|---|
| `Y[t]` | Variable-length observed read t |
| `THETA[c, x]` | Probability of base x under composite symbol c |
| `a_priori_probs[i, c]` | Incoming probability of symbol c at position i |
| `M_d_phi[t, i, a]` | Forward message at drift `Dmin + a` before position i |
| `M_d_phi_back[t, i+1, b]` | Backward message from the next drift state |
| `M_x_chi[x, t]` | Evidence for a possible base from read t |
| `M_theta_chi[c, t]` | Prior times the product of symbol evidence from all reads except t |

The original outbound calculation multiplies by the local prior. Pass `include_prior=True` to reproduce that convention. The four experimental receivers use the default likelihood output. The prior already influences both drift sweeps. With a uniform prior the final normalization gives the same answer under either convention. A zero incoming probability excludes the candidate in the pruned receiver.

## How AGP and damping interact

[agp.py](agp.py) computes the conditional probability that input i generated output j given a read length. It uses these weights to fit base frequencies by ridge regression, then scores the distance to every recipe. The score table depends only on the reads and is reused across rounds.

The default cutoff is the 97th percentile of true-symbol scores from 48 independent calibration words. Feedback changes the ranking on every retry. At each position the best candidate always survives. APP sees a normalized prior over survivors. When any candidates are omitted they share 1% of the outbound mass. The readable loops still visit all symbol rows, including rows with zero weight.

For **posterior** feedback, normalize `maximum(likelihood, 1e-12) * extrinsic`. For **extrinsic** feedback, use the LDPC check messages directly. Damping normalizes `sqrt(previous * new)`. The previous distribution is the full prior before pruning, initially uniform. Passing a masked prior here would keep excluded symbols at zero across retries.

## Try it

```sh
python -m readable.demo
python -m readable.demo --method dagp --depth 40 --feedback extrinsic --rounds 3
python -m readable.demo --study --method app --alpha 1.05 --depth 100 --index 0 --rounds 1
```

The last command is intentionally slow. Study mode uses 16 words of length 128, a length-2,048 GF(256) code with 768 checks and matrix seed 0, and the local Figure 14 random stream. Switching feedback alone retains that stream. The original Linux run uses different seeds and matrix 1.

In the full studies a receiver stops on parity success or after 20 outer rounds of up to 20 LDPC iterations each. Compare the returned symbols with the transmitted codeword to score BLER. A different valid codeword still counts as a block error. The default demo uses shorter limits. Demo seconds measure the readable Python implementation only.
