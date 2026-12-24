"""Step curves, fitted term by term in repeated cycles with early stopping."""

import math
import numpy as np, numba as nb

LIM = 20.0


@nb.njit(cache=True, fastmath=True, error_model="numpy", inline="always")
def _step(ga, gs, h1, h2, h3, lam, mode):
    """penalized Newton step of one leaf and the change of the quadratic approximation of the loss"""
    if mode == 0:
        d = -ga / (h1 + lam)
        return d, 0.0, -0.5 * ga * d
    if mode == 2:
        d = -ga / (h1 + lam)
        e = -gs / (h3 + 0.5 * lam)
        return d, e, -0.5 * (ga * d + gs * e)
    a = h1 + lam
    c = h3 + 0.5 * lam
    det = a * c - h2 * h2
    d = -(c * ga - h2 * gs) / det
    e = -(a * gs - h2 * ga) / det
    return d, e, -0.5 * (ga * d + gs * e)


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _grad(y, A, S, w, idx, mode, g):
    """first and second derivatives of the loss for every sample"""
    for ii in range(len(idx)):
        i = idx[ii]
        if mode == 1:
            v = 1 / S[i]
            mu = A[i] * v
            q = w[i]
            e = mu - y[i]
            g[i, 0] = q * e
            g[i, 1] = q * 0.5 * (y[i] * y[i] - mu * mu - v)
            g[i, 2] = q * v
            g[i, 3] = -q * mu * v
            g[i, 4] = q * (mu * mu * v + 0.5 * v * v)
        elif mode == 0:
            g[i, 0] = w[i] * (A[i] - y[i])
            g[i, 1] = 0
            g[i, 2] = w[i]
            g[i, 3] = 0
            g[i, 4] = 0
        else:
            p = math.exp(max(min(S[i], LIM), -LIM))
            q = w[i]
            e = A[i] - y[i]
            g[i, 0] = q * p * e
            g[i, 1] = q * 0.5 * (p * e * e - 1)
            g[i, 2] = q * p
            g[i, 3] = 0
            g[i, 4] = q * 0.5


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _cut(G, lo, hi, lam, mode, minleaf, L, R, tt):
    """best split of an ordered set of bins"""
    tt[:] = 0
    for b in range(lo, hi):
        for k in range(6):
            tt[k] += G[b, k]
    g0 = _step(tt[0], tt[1], tt[2], tt[3], tt[4], lam, mode)[2]
    best = 1e-12
    bc = -1
    L[:] = 0
    for b in range(lo, hi - 1):
        if G[b, 5] == 0:
            continue
        for k in range(6):
            L[k] += G[b, k]
        if L[5] < minleaf:
            continue
        if tt[5] - L[5] < minleaf:
            break
        for k in range(5):
            R[k] = tt[k] - L[k]
        gg = (
            _step(L[0], L[1], L[2], L[3], L[4], lam, mode)[2]
            + _step(R[0], R[1], R[2], R[3], R[4], lam, mode)[2]
            - g0
        )
        if gg > best:
            best = gg
            bc = b + 1
    return best, bc


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _quad(C, P, Q, lam, mode, minleaf, q):
    """best tree of depth two on a grid of bins: one split of the first variable, then one of the second on each side"""
    bg = -1e18
    bo = 0
    c1 = 1
    c2 = 0
    c3 = 0
    for o in range(2):
        P1 = P if o == 0 else Q
        Q1 = Q if o == 0 else P
        for i in range(1, P1):
            tg = 0.0
            e0 = 0
            e1 = 0
            for side in range(2):
                x0 = 0 if side == 0 else i
                x1 = i if side == 0 else P1
                bb = -1e18
                bj = 0
                for j in range(1, Q1):
                    g_ = 0.0
                    for part in range(2):
                        y0 = 0 if part == 0 else j
                        y1 = j if part == 0 else Q1
                        for k in range(6):
                            q[k] = (
                                C[x1, y1, k] - C[x0, y1, k] - C[x1, y0, k] + C[x0, y0, k]
                                if o == 0
                                else C[y1, x1, k] - C[y0, x1, k] - C[y1, x0, k] + C[y0, x0, k]
                            )
                        if q[5] < minleaf:
                            g_ -= 1e9
                        else:
                            g_ += _step(q[0], q[1], q[2], q[3], q[4], lam, mode)[2]
                    if g_ > bb:
                        bb = g_
                        bj = j
                tg += bb
                if side == 0:
                    e0 = bj
                else:
                    e1 = bj
            if tg > bg:
                bg = tg
                bo = o
                c1 = i
                c2 = e0
                c3 = e1
    return bg, bo, c1, c2, c3


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _cum(G, P, Q, C):
    """cumulative sums on a grid"""
    for i in range(P):
        for j in range(Q):
            for k in range(6):
                C[i + 1, j + 1, k] = G[i * Q + j, k] + C[i, j + 1, k] + C[i + 1, j, k] - C[i, j, k]


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def crps_sum(y, A, S, idx, mode):
    """validation loss: CRPS, or squared error for the one-number model"""
    L = 0.0
    for ii in range(len(idx)):
        i = idx[ii]
        if mode == 0:
            L += (y[i] - A[i]) ** 2
            continue
        if mode == 1:
            mu = A[i] / S[i]
            sd = S[i] ** (-0.5)
        else:
            mu = A[i]
            sd = math.exp(-0.5 * max(min(S[i], LIM), -LIM))
        z = (y[i] - mu) / sd
        L += sd * (
            z * math.erf(z / 1.4142135623730951)
            + 2 * math.exp(-0.5 * z * z) / 2.5066282746310002
            - 0.5641895835477563
        )
    return L


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def boost(Z, nbin, kind, KB, y, w, tr, va, mode, nu, lam, rounds, patience, floor, minleaf, c0, a0, s0):
    """fit of all terms with early stopping. The smallest possible value of S is at least `floor`"""
    n, T = Z.shape
    mx = nbin.max()
    a = a0.copy()
    s = s0.copy()
    ba = a.copy()
    bs = s.copy()
    A = np.zeros(n)
    S = np.full(n, c0)
    m = np.zeros(T)
    W = c0
    for t in range(T):
        if mode == 1:
            lo = 1e18
            for b in range(nbin[t]):
                lo = min(lo, s[t, b])
            m[t] = lo
            W += lo
        for i in range(n):
            A[i] += a[t, Z[i, t]]
            S[i] += s[t, Z[i, t]]
    G = np.zeros((mx, 6))
    D = np.zeros((mx, 2))
    g = np.zeros((n, 5))
    L = np.zeros(6)
    R = np.zeros(6)
    tt = np.zeros(6)
    q = np.zeros(6)
    ed = np.zeros(4, np.int64)
    kb = KB.max() + 1
    kp = 1
    for t in range(T):
        kp = max(kp, nbin[t] // KB[t] + 1 if kind[t] else 1)
    C = np.zeros((kp + 1, kb + 1, 6))
    nva = len(va)
    best = crps_sum(y, A, S, va, mode) / nva
    since = 0
    for _ in range(rounds):
        for t in range(T):
            B = nbin[t]
            G[:B] = 0
            D[:B] = 0
            _grad(y, A, S, w, tr, mode, g)
            for ii in range(len(tr)):
                i = tr[ii]
                b = Z[i, t]
                for k in range(5):
                    G[b, k] += g[i, k]
                G[b, 5] += 1
            lim = floor - (W - m[t])
            if kind[t] == 0:
                _, c1 = _cut(G, 0, B, lam, mode, minleaf, L, R, tt)
                ne = 1
                ed[0] = 0
                if c1 > 0:
                    g1, u1 = _cut(G, 0, c1, lam, mode, minleaf, L, R, tt)
                    g2, u2 = _cut(G, c1, B, lam, mode, minleaf, L, R, tt)
                    if u1 > 0 and (u2 < 0 or g1 >= g2):
                        ed[1] = u1
                        ed[2] = c1
                        ne = 3
                    elif u2 > 0:
                        ed[1] = c1
                        ed[2] = u2
                        ne = 3
                    else:
                        ed[1] = c1
                        ne = 2
                ed[ne] = B
                for k in range(ne):
                    tt[:] = 0
                    for b in range(ed[k], ed[k + 1]):
                        for z in range(6):
                            tt[z] += G[b, z]
                    da, ds, _ = _step(tt[0], tt[1], tt[2], tt[3], tt[4], lam, mode)
                    for b in range(ed[k], ed[k + 1]):
                        D[b, 0] = nu * da
                        D[b, 1] = nu * ds
            else:
                Q = KB[t]
                P = B // Q
                C[:] = 0
                _cum(G, P, Q, C)
                bg, bo, c1, c2, c3 = _quad(C, P, Q, lam, mode, minleaf, q)
                if bg > 0:
                    P1 = P if bo == 0 else Q
                    Q1 = Q if bo == 0 else P
                    for side in range(2):
                        cj = c2 if side == 0 else c3
                        x0 = 0 if side == 0 else c1
                        x1 = c1 if side == 0 else P1
                        for part in range(2):
                            y0 = 0 if part == 0 else cj
                            y1 = cj if part == 0 else Q1
                            for k in range(6):
                                q[k] = (
                                    C[x1, y1, k] - C[x0, y1, k] - C[x1, y0, k] + C[x0, y0, k]
                                    if bo == 0
                                    else C[y1, x1, k] - C[y0, x1, k] - C[y1, x0, k] + C[y0, x0, k]
                                )
                            da, ds, _ = _step(q[0], q[1], q[2], q[3], q[4], lam, mode)
                            for u in range(x0, x1):
                                for v in range(y0, y1):
                                    b = u * Q + v if bo == 0 else v * Q + u
                                    D[b, 0] = nu * da
                                    D[b, 1] = nu * ds
            lo = 1e18
            for b in range(B):
                x = s[t, b] + D[b, 1]
                if mode == 1:
                    x = max(x, lim)
                elif mode == 2:
                    x = max(min(x, LIM), -LIM)
                D[b, 1] = x - s[t, b]
                s[t, b] = x
                a[t, b] += D[b, 0]
                lo = min(lo, x)
            if mode == 1:
                W += lo - m[t]
                m[t] = lo
            for i in range(n):
                b = Z[i, t]
                A[i] += D[b, 0]
                S[i] += D[b, 1]
        l = crps_sum(y, A, S, va, mode) / nva
        if l < best * (1 - 1e-4):
            best = l
            since = 0
            ba[:] = a
            bs[:] = s
        else:
            since += 1
            if since >= patience:
                break
    return ba, bs, best


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def pair_gains(Z, nbin, y, w, A, S, idx, mode, lam, minleaf):
    """gain of the best tree of depth two for every pair of variables"""
    n, d = Z.shape
    g = np.zeros((n, 5))
    _grad(y, A, S, w, idx, mode, g)
    K = nbin.max()
    C = np.zeros((K + 1, K + 1, 6))
    G = np.zeros((K * K, 6))
    q = np.zeros(6)
    out = np.full((d, d), -1.0)
    for i in range(d):
        for j in range(i + 1, d):
            P = nbin[i]
            Q = nbin[j]
            if P < 2 or Q < 2:
                continue
            G[: P * Q] = 0
            C[:] = 0
            for ii in range(len(idx)):
                r = idx[ii]
                b = Z[r, i] * Q + Z[r, j]
                for k in range(5):
                    G[b, k] += g[r, k]
                G[b, 5] += 1
            _cum(G, P, Q, C)
            out[i, j] = _quad(C, P, Q, lam, mode, minleaf, q)[0]
    return out
