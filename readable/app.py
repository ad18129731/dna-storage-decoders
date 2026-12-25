"""Single-word APP. Compare code/history/app_calc.py for the original loops."""
import numpy as np


def app_calc(Y, THETA, a_priori_probs, p_ins, p_del, Dmin, Dmax, p_sub=np.eye(4),
             *, include_prior=False):
    """Forward, backward and outbound passes for one word.

    Y[t] is read t. THETA[c, x] gives the probability of base x for symbol c.
    a_priori_probs[i, c] is the incoming prior at position i.
    Return n by m normalized messages. The LDPC receiver needs likelihoods.
    include_prior=True reproduces the original final posterior multiplication.
    """
    THETA = np.asarray(THETA, dtype=float)
    a_priori_probs = np.asarray(a_priori_probs, dtype=float)
    p_sub = np.asarray(p_sub, dtype=float)
    r = len(Y)
    n = len(a_priori_probs)
    m, z = THETA.shape
    states = range(Dmin, Dmax + 1)
    if r == 0 or 0 not in states or any(len(y)-n not in states for y in Y):
        raise ValueError("Need reads with initial and final drift inside the bounds.")
    if (a_priori_probs.shape != (n, m) or np.any(a_priori_probs < 0)
            or not np.isfinite(a_priori_probs).all() or np.any(a_priori_probs.sum(1) == 0)):
        raise ValueError("Each position needs a valid prior with positive mass.")

    def transition(d, d_next):
        # At either boundary the disallowed probability stays at d.
        up = p_ins if d < Dmax else 0.0
        down = p_del if d > Dmin else 0.0
        if d_next == d + 1:
            return up
        if d_next == d - 1:
            return down
        return 1 - up - down

    def phi_prob(d_i, d_i1, y_t, i):
        """Return phi(x, d_i, d_i1) for all four x at once."""
        prob = np.full(z, transition(d_i, d_i1), dtype=float)
        # This range has length 0 for a deletion, 1 for a stay, 2 for a copy.
        for j in range(i + d_i, i + d_i1 + 1):
            if j < 0 or j >= len(y_t):
                return np.zeros(z)
            prob *= p_sub[y_t[j]]
        return prob

    def transitions(y_t, i):
        """Only neighbouring drift states can be connected."""
        for d_i in states:
            for d_i1 in (d_i - 1, d_i, d_i + 1):
                if d_i1 in states:
                    yield d_i - Dmin, d_i1 - Dmin, phi_prob(d_i, d_i1, y_t, i)

    def to_symbols(M_x_chi):
        # A per-read scale cancels on normalization. A read with no feasible
        # contribution has a neutral likelihood of one in the native receiver.
        for t in range(r):
            peak = M_x_chi[:, t].max()
            if peak > 0:
                M_x_chi[:, t] /= peak
            else:
                M_x_chi[:, t] = 1
        return THETA @ M_x_chi

    def to_bases(M_x_chi, prior):
        M_chi_theta = to_symbols(M_x_chi)
        M_theta_chi = np.zeros((m, r))
        for t in range(r):
            # Read t receives the product from every OTHER read and the prior.
            others = np.delete(M_chi_theta, t, axis=1)
            M_theta_chi[:, t] = prior * np.prod(others, axis=1)
        M_x_phi = THETA.T @ M_theta_chi
        for t in range(r):
            peak = M_x_phi[:, t].max()
            if peak > 0:
                M_x_phi[:, t] /= peak
        return M_x_phi

    # FORWARD. All reads begin at drift zero.
    M_d_phi = np.zeros((r, n + 1, len(states)))
    M_d_phi[:, 0, -Dmin] = 1
    for i in range(n):
        M_x_chi = np.zeros((z, r))
        for t in range(r):
            for a, b, phi in transitions(Y[t], i):
                M_x_chi[:, t] += M_d_phi[t, i, a] * phi

        M_x_phi = to_bases(M_x_chi, a_priori_probs[i])
        for t in range(r):
            for a, b, phi in transitions(Y[t], i):
                M_d_phi[t, i+1, b] += M_d_phi[t, i, a] * (phi @ M_x_phi[:, t])
            total = M_d_phi[t, i+1].sum()
            if total > 0:
                M_d_phi[t, i+1] /= total

    # BACKWARD. Each final drift is observed through that read's length.
    M_d_phi_back = np.zeros_like(M_d_phi)
    for t in range(r):
        M_d_phi_back[t, n, len(Y[t]) - n - Dmin] = 1
    for i in reversed(range(n)):
        M_x_chi = np.zeros((z, r))
        for t in range(r):
            for a, b, phi in transitions(Y[t], i):
                M_x_chi[:, t] += phi * M_d_phi_back[t, i+1, b]

        M_x_phi = to_bases(M_x_chi, a_priori_probs[i])
        for t in range(r):
            for a, b, phi in transitions(Y[t], i):
                M_d_phi_back[t, i, a] += (phi @ M_x_phi[:, t]) * M_d_phi_back[t, i+1, b]
            total = M_d_phi_back[t, i].sum()
            if total > 0:
                M_d_phi_back[t, i] /= total

    # OUTBOUND. Combine both directions and include all r reads.
    APP = np.zeros((n, m))
    for i in range(n):
        M_x_chi = np.zeros((z, r))
        for t in range(r):
            for a, b, phi in transitions(Y[t], i):
                M_x_chi[:, t] += M_d_phi[t, i, a] * phi * M_d_phi_back[t, i+1, b]

        M_chi_theta = to_symbols(M_x_chi)
        prior = a_priori_probs[i]
        # Sum logs to avoid underflow in a long product. A zero prior marks
        # a symbol excluded by AGP. Full APP uses every symbol.
        with np.errstate(divide="ignore"):
            log_likelihood = np.log(M_chi_theta).sum(axis=1)
            log_likelihood[prior == 0] = -np.inf
            if include_prior:
                log_likelihood += np.log(prior)
        best = log_likelihood.max()
        if not np.isfinite(best):
            raise ValueError(f"No supported symbol explains position {i}.")
        likelihood = np.exp(log_likelihood - best)
        APP[i] = likelihood / likelihood.sum()
    return APP
