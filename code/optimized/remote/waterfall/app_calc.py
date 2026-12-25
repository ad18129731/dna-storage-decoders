import numpy as np


def app_calc(Y, THETA, a_priori_probs, p_ins, p_del, Dmin, Dmax, p_sub=np.eye(4),
             dtype=np.float64, chunk_bytes=256 * 2**20, *, policy=None, trace=None, restrict_output=False, output_table=None, output_mask=None):
    # Same inputs/outputs as the original. Extra knobs:
    #   dtype        = np.float64 (default, matches the original) or np.float32 (about 2x less memory traffic)
    #   chunk_bytes  = memory budget for the batched final combine step
    #
    # Assumes THETA is non-negative (probability-like vectors). Everything that is rescaled is
    # scale-invariant per read, so results match the original up to floating point rounding.
    #
    # Layout: every per-read quantity is stored as [read t, ...] (r x m, r x z), not m x r, so the
    # leave-one-out cumprods run along axis 0 (vectorised over the contiguous symbol axis) and the
    # rescaling happens on the small r x z arrays instead of the large r x m ones.
    THETA = np.asarray(THETA, dtype=dtype)
    a_priori_probs = np.asarray(a_priori_probs, dtype=dtype)
    p_sub = np.asarray(p_sub, dtype=dtype)
    r = len(Y)
    n = len(a_priori_probs)
    m = len(THETA)
    z = THETA.shape[1]
    D = np.arange(Dmin, Dmax + 1)
    ND = len(D)

    p_stay = (1 - p_ins * (D < Dmax) - p_del * (D > Dmin)).astype(dtype)
    p_up = (p_ins * (D < Dmax)).astype(dtype)
    p_down = (p_del * (D > Dmin)).astype(dtype)

    PAD = max(-Dmin, Dmax) + 2
    width = max(max(len(read) for read in Y), n) + 2 * PAD + 2
    read_probs = np.zeros((r, width, z), dtype=dtype)
    for t in range(r):
        read = np.asarray(Y[t], dtype=int)
        read_probs[t, PAD:PAD + len(read)] = p_sub[read]
    read_index = np.arange(n)[:, None] + D[None, :] + PAD            # n x ND

    tail = np.array([len(read) for read in Y]) - n
    valid = (tail >= Dmin) & (tail <= Dmax)

    theta_colsum = THETA.sum(axis=0)    # z; (THETA @ x) has a positive entry  <=>  theta_colsum @ x > 0

    # ---- phi terms are built per position (or per chunk), never for all n at once ----
    def phis(i):
        base = read_probs[:, read_index[i]]            # r x ND x z
        nxt = read_probs[:, read_index[i] + 1]
        return p_stay[None, :, None] * base, p_up[None, :, None] * base * nxt

    def bmv(v, A):
        # batched vec-mat over reads: v r x ND, A r x ND x z -> r x z (BLAS batched matmul)
        return np.matmul(v[:, None, :], A)[:, 0, :]

    def shift_down(x):   # out[..., d] = x[..., d - 1]
        out = np.zeros_like(x)
        out[..., 1:] = x[..., :-1]
        return out

    def shift_up(x):     # out[..., d] = x[..., d + 1]
        out = np.zeros_like(x)
        out[..., :-1] = x[..., 1:]
        return out

    def normalise(x):
        total = x.sum(axis=1, keepdims=True)
        total[total == 0] = 1.0
        return x / total

    def chi_to_theta(Mx, Th_T):
        # Mx: r x z. Rescale on the small array BEFORE the GEMM; Th_T: z x m_active. Returns r x m_active.
        peak = Mx.max(axis=1)
        usable = valid & ((Mx @ theta_colsum) > 0)
        Mx = Mx / np.where(peak > 0, peak, 1.0)[:, None]
        M = Mx @ Th_T
        M[~usable] = 1.0
        return M

    def theta_to_x(M, Th_prior):
        # leave-one-out product over reads (prefix * suffix, no division), then ONE GEMM with the
        # prior folded into Th_prior (m_active x z). Rescale afterwards on the r x z result.
        k = M.shape[1]
        prefix = np.empty((r, k), dtype=dtype)
        suffix = np.empty((r, k), dtype=dtype)
        prefix[0] = 1.0
        suffix[-1] = 1.0
        if r > 1:
            np.cumprod(M[:-1], axis=0, out=prefix[1:])
            suffix[:-1] = np.cumprod(M[:0:-1], axis=0)[::-1]
        prefix *= suffix
        Mx = prefix @ Th_prior                          # r x z
        s = Mx.max(axis=1)
        s[s == 0] = 1.0
        return Mx / s[:, None]

    if policy is not None:
        from selective import PROXIES
        policy.prepare(THETA, a_priori_probs)

    def step_x(Mx, i):
        if policy is not None and policy.cheap(Mx):
            if policy.mode == "independent":
                return np.ones_like(Mx)  # no cross-read alignment information
            if policy.mode == "subset":
                # Keep all light combinations for the most supported heavy base.
                group = slice(policy.leading_base, None, 4)
                recipes = THETA[group]
                weights = a_priori_probs[i, group, None]
                if weights.sum() > 0:
                    return theta_to_x(chi_to_theta(Mx, recipes.T), recipes * weights)
                # Zero group prior: fall back to the original active set below.
            else:
                messages = chi_to_theta(Mx, PROXIES.T)
                return theta_to_x(messages, PROXIES * policy.heavy_prior[i, :, None])

        # prune symbols with zero prior: they contribute exactly zero to theta_to_x
        act = np.flatnonzero(a_priori_probs[i] > 0)
        Th = THETA[act]
        return theta_to_x(chi_to_theta(Mx, Th.T), Th * a_priori_probs[i, act, None])

    def gains(stay, ins, L):
        # L: r x z letter guess
        g_stay = np.matmul(stay, L[:, :, None])[..., 0]
        g_ins = np.matmul(ins, L[:, :, None])[..., 0]
        g_del = L.sum(axis=1)[:, None] * p_down[None, :]
        return g_stay, g_ins, g_del

    # FORWARD
    M_d_phi = np.zeros((r, n + 1, ND), dtype=dtype)
    M_d_phi[:, 0, -Dmin] = 1.0
    for i in range(n):
        fd = M_d_phi[:, i]
        stay, ins = phis(i)
        Mx = bmv(fd, stay + ins + p_down[None, :, None])
        L = step_x(Mx, i)
        gs, gi, gd = gains(stay, ins, L)
        M_d_phi[:, i + 1] = normalise(fd * gs + shift_down(fd * gi) + shift_up(fd * gd))

    if trace is not None:
        # Interior drift after each input, excluding known start and end.
        trace["drift"] = D[M_d_phi[:, 1:n].argmax(axis=2)]

    # BACKWARD
    M_d_phi_back = np.zeros((r, n + 1, ND), dtype=dtype)
    M_d_phi_back[valid, n, tail[valid] - Dmin] = 1.0
    M_d_phi_back[~valid, n] = 1.0 / ND
    for i in reversed(range(n)):
        bd = M_d_phi_back[:, i + 1]
        bdu, bdd = shift_up(bd), shift_down(bd)
        stay, ins = phis(i)
        Mx = bmv(bd, stay) + bmv(bdu, ins) + (bdd * p_down[None, :]).sum(axis=1)[:, None]
        L = step_x(Mx, i)
        gs, gi, gd = gains(stay, ins, L)
        M_d_phi_back[:, i] = normalise(bd * gs + bdu * gi + bdd * gd)

    if output_table is not None:
        THETA = output_table
        m = len(THETA)
    if output_mask is not None:
        assert output_mask.shape == (n,m)
        restrict_output = True
    elif restrict_output:
        output_mask = a_priori_probs
    # COMBINE: no dependence between positions, so batch chunks of positions into one big GEMM each
    APP = np.zeros((n, m), dtype=dtype)
    itemsize = np.dtype(dtype).itemsize
    c = max(1, int(chunk_bytes // (r * max(m, ND * z) * itemsize)))
    for i0 in range(0, n, c):
        i1 = min(n, i0 + c)
        cc = i1 - i0
        fd = M_d_phi[:, i0:i1]                              # r x cc x ND
        bd = M_d_phi_back[:, i0 + 1:i1 + 1]
        bdu, bdd = shift_up(bd), shift_down(bd)
        ridx = read_index[i0:i1]                            # cc x ND
        base = read_probs[:, ridx]                          # r x cc x ND x z
        nxt = read_probs[:, ridx + 1]
        A = (base * (p_stay * bd)[..., None]
             + base * nxt * (p_up * bdu)[..., None]
             + (p_down * bdd)[..., None])
        Mx = np.matmul(fd.reshape(-1, 1, ND), A.reshape(-1, ND, z))[:, 0, :]   # (r*cc) x z

        peak = Mx.max(axis=1)
        usable = np.broadcast_to(valid[:, None], (r, cc)).reshape(-1) & ((Mx @ theta_colsum) > 0)
        if trace is not None and trace.get("collect_votes", False):
            # Before the final alphabet projection, marginalize each read's
            # drift transitions and give each usable read one soft base vote.
            votes = normalise(Mx)
            votes[~usable] = 1 / z
            if i0 == 0:
                trace["votes"] = np.empty((n, z), dtype=dtype)
            trace["votes"][i0:i1] = votes.reshape(r, cc, z).mean(axis=0)
        if restrict_output:
            # Output support is independent of the drift alphabet.
            evidence = (Mx / np.where(peak > 0, peak, 1.0)[:, None]).reshape(r, cc, z)
            evidence[~usable.reshape(r,cc)] = 1
            for j in range(cc):
                active = np.flatnonzero(output_mask[i0+j] > 0)
                products = evidence[:,j] @ THETA[active].T
                with np.errstate(divide="ignore"):
                    log_scores = np.log(products).sum(axis=0)
                scores = np.exp(log_scores - log_scores.max())
                APP[i0+j, active] = scores / scores.sum()
            continue

        Mct = (Mx / np.where(peak > 0, peak, 1.0)[:, None]) @ THETA.T          # (r*cc) x m, one big GEMM
        with np.errstate(divide='ignore'):
            np.log(Mct, out=Mct)
        Mct[~usable] = 0.0                                  # unusable reads contribute log(1) = 0
        log_psi = Mct.reshape(r, cc, m).sum(axis=0)         # cc x m
        pk = log_psi.max(axis=1)
        ok = np.isfinite(pk)
        if ok.any():
            e = np.exp(log_psi[ok] - pk[ok, None])
            APP[i0:i1][ok] = e / e.sum(axis=1, keepdims=True)

    return APP