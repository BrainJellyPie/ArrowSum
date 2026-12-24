"""Smooth curves: piecewise linear functions of one variable and of a pair of variables, fitted jointly."""

import numpy as np, numba as nb
from scipy.optimize import minimize
from step_curves import LIM


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def objective(th, P, Q, V, y, w, mode, ga, gs):
    """mean negative log-likelihood and its gradient"""
    n, T, m = Q.shape
    L = 0.0
    ga[:] = 0
    gs[:] = 0
    c = th[2 * P]
    gc = 0.0
    sw = w.sum()
    for i in range(n):
        if w[i] == 0:
            continue
        A = 0.0
        S = c
        for t in range(T):
            for k in range(m):
                q = Q[i, t, k]
                v = V[i, t, k]
                A += v * th[q]
                S += v * th[P + q]
        if mode == 1:
            mu = A / S
            l = 0.5 * S * (y[i] - mu) ** 2 - 0.5 * np.log(S)
            e = mu - y[i]
            f = 0.5 * (y[i] * y[i] - mu * mu - 1 / S)
        elif mode == 2:
            p = np.exp(min(max(S, -LIM), LIM))
            l = 0.5 * p * (y[i] - A) ** 2 - 0.5 * S
            e = p * (A - y[i])
            f = 0.5 * (p * (y[i] - A) ** 2 - 1)
        else:
            l = 0.5 * (y[i] - A) ** 2
            e = A - y[i]
            f = 0.0
        L += w[i] * l
        e *= w[i] / sw
        f *= w[i] / sw
        gc += f
        for t in range(T):
            for k in range(m):
                q = Q[i, t, k]
                v = V[i, t, k]
                ga[q] += e * v
                gs[q] += f * v
    return L / sw, gc


def knots(x, K):
    """knots at quantiles of the training values"""
    u = np.unique(x)
    q = u if len(u) <= K else np.unique(np.quantile(x, np.linspace(0, 1, K)))
    return q if len(q) > 1 else np.r_[q, q[-1] + 1]


def _loc(k, x):
    x = np.clip(x, k[0], k[-1])
    i = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(k) - 2)
    return i, (x - k[i]) / (k[i + 1] - k[i])


class Basis:
    """values of the piecewise linear and bilinear functions"""

    def __init__(self, X, pairs, K, Kp):
        d = X.shape[1]
        self.k = [knots(X[:, j], K) for j in range(d)]
        self.kp = [knots(X[:, j], Kp) for j in range(d)]
        self.pairs = list(pairs)
        self.size = [len(k) for k in self.k] + [len(self.kp[a]) * len(self.kp[b]) for a, b in pairs]
        self.o = np.cumsum([0] + self.size)
        self.P = int(self.o[-1])
        E = []
        for j, k in enumerate(self.k):
            E += [(self.o[j] + a, self.o[j] + a + 1) for a in range(len(k) - 1)]
        for t, (a, b) in enumerate(self.pairs):
            A, B, o = len(self.kp[a]), len(self.kp[b]), self.o[d + t]
            E += [(o + i * B + j, o + (i + 1) * B + j) for i in range(A - 1) for j in range(B)] + [
                (o + i * B + j, o + i * B + j + 1) for i in range(A) for j in range(B - 1)
            ]
        self.E = np.array(E)

    def map(self, X):
        n, d = X.shape
        T = d + len(self.pairs)
        m = 4 if self.pairs else 2
        Q = np.zeros((n, T, m), np.int64)
        V = np.zeros((n, T, m))
        for j in range(d):
            i, f = _loc(self.k[j], X[:, j])
            Q[:, j, 0], Q[:, j, 1], V[:, j, 0], V[:, j, 1] = self.o[j] + i, self.o[j] + i + 1, 1 - f, f
        for t, (a, b) in enumerate(self.pairs):
            i, f = _loc(self.kp[a], X[:, a])
            j, g = _loc(self.kp[b], X[:, b])
            B = len(self.kp[b])
            o = self.o[d + t]
            for q, (di, dj, v) in enumerate(
                [(0, 0, (1 - f) * (1 - g)), (0, 1, (1 - f) * g), (1, 0, f * (1 - g)), (1, 1, f * g)]
            ):
                Q[:, d + t, q] = o + (i + di) * B + j + dj
                V[:, d + t, q] = v
        return Q, V


def solve(B, Q, V, y, w, la, ls, mode, th0=None, it=300, floor=0.05, trace=None):
    """penalized fit with a quasi-Newton method for problems with bounds"""
    P, E = B.P, B.E
    ga, gs = np.empty(P), np.empty(P)

    def f(th):
        L, gc = objective(th, P, Q, V, y, w, mode, ga, gs)
        a, t = th[:P], th[P : 2 * P]
        da, dt = a[E[:, 1]] - a[E[:, 0]], t[E[:, 1]] - t[E[:, 0]]
        g = np.empty(2 * P + 1)
        L += la * da @ da + 1e-4 * a @ a
        g[:P] = ga + 2 * la * (np.bincount(E[:, 1], da, P) - np.bincount(E[:, 0], da, P)) + 0.0002 * a
        L += ls * dt @ dt + 1e-4 * t @ t
        g[P : 2 * P] = gs + 2 * ls * (np.bincount(E[:, 1], dt, P) - np.bincount(E[:, 0], dt, P)) + 0.0002 * t
        g[-1] = gc
        return L, g

    if th0 is None:
        th0 = np.zeros(2 * P + 1)
        th0[-1] = 1.0 if mode == 1 else 0.0
    b = [(None, None)] * P + (
        [(0, None)] * P + [(floor, None)]
        if mode == 1
        else [(None, None)] * (P + 1) if mode == 2 else [(0, 0)] * (P + 1)
    )
    cb = None if trace is None else lambda th: trace.append(f(th)[0])
    r = minimize(
        f,
        th0,
        jac=True,
        method="L-BFGS-B",
        bounds=b,
        callback=cb,
        options=dict(maxiter=it, maxcor=15, maxfun=10**6),
    )
    return r.x


def terms(B, th, Q, V):
    """push and evidence of every term"""
    P = B.P
    return (V * th[:P][Q]).sum(2), (V * th[P : 2 * P][Q]).sum(2)
