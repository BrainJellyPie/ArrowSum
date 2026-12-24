"""ArrowSum, an additive model with arrows as terms.

A term t (one variable or one pair of variables) contributes the arrow (s_t, a_t),
where s_t >= 0 is the evidence and a_t is the push. The arrows of a sample end at
(S, A). The prediction is A / S, and the predicted variance is 1 / S.

mode "arrow"        S and A are additive (ArrowSum)
mode "one_number"   the mean is additive, and the variance is constant
mode "two_numbers"  the mean and the logarithm of the inverse variance are additive
"""

import numpy as np
from scipy.special import erf
from step_curves import boost, pair_gains, LIM
import smooth_curves


def crps_gauss(y, mu, sd):
    """continuous ranked probability score of a normal distribution"""
    z = (y - mu) / sd
    return sd * (z * erf(z / np.sqrt(2)) + 2 * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))


def nll_gauss(y, mu, sd):
    """negative log-likelihood of a normal distribution"""
    return 0.5 * ((y - mu) / sd) ** 2 + np.log(sd) + 0.5 * np.log(2 * np.pi)


def crps_scale(y, mu, sd):
    """common factor of the standard deviation with the lowest CRPS (golden-section search)"""
    f = lambda t: crps_gauss(y, mu, np.exp(t) * sd).mean()
    a, b = np.log(np.sqrt(np.mean(((y - mu) / sd) ** 2)) + 1e-9) + np.array([-4.0, 0.7])
    r = (np.sqrt(5) - 1) / 2
    c, d = b - r * (b - a), a + r * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - r * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + r * (b - a)
            fd = f(d)
    return float(np.exp((a + b) / 2))


def edges(x, K):
    """borders of at most K bins with similar numbers of samples"""
    u = np.unique(x)
    if len(u) <= K:
        return (u[1:] + u[:-1]) / 2
    return np.unique(np.quantile(x, np.linspace(0, 1, K + 1)[1:-1], method="midpoint"))


class Bins:
    """bins of the variables and of the pairs of variables"""

    def __init__(self, X, K, Kp):
        self.e = [edges(X[:, j], K) for j in range(X.shape[1])]
        self.ep = [edges(X[:, j], Kp) for j in range(X.shape[1])]
        self.pairs = []

    def mains(self, X):
        return np.stack([np.searchsorted(e, X[:, j]) for j, e in enumerate(self.e)], 1).astype(np.int64)

    def coarse(self, X):
        return np.stack([np.searchsorted(e, X[:, j]) for j, e in enumerate(self.ep)], 1).astype(np.int64)

    def map(self, X):
        Z = self.mains(X)
        if not self.pairs:
            return Z
        c = self.coarse(X)
        return np.concatenate(
            [Z] + [(c[:, a] * (len(self.ep[b]) + 1) + c[:, b])[:, None] for a, b in self.pairs], 1
        )

    def shape(self):
        d = len(self.e)
        nb = np.array(
            [len(e) + 1 for e in self.e]
            + [(len(self.ep[a]) + 1) * (len(self.ep[b]) + 1) for a, b in self.pairs]
        )
        return (
            nb,
            np.array([0] * d + [1] * len(self.pairs)),
            np.array([1] * d + [len(self.ep[b]) + 1 for a, b in self.pairs]),
        )


class ArrowSum:
    """fit(X, y), predict(X), predict_dist(X) and arrows(X)"""

    def __init__(
        self,
        mode="arrow",
        pairs=True,
        bags=8,
        nu=0.1,
        lam=2.0,
        K=128,
        Kp=12,
        rounds=3000,
        patience=50,
        floor=0.05,
        minleaf=4,
        max_pairs=40,
        knots=10,
        pair_knots=6,
        smooth=(1e-5, 1e-4, 0.001, 0.01),
        smooth_ratio=(0.1, 1.0, 10.0, 100.0),
        tune_bags=2,
        seed=0,
        criterion="crps",
    ):
        self.mode = {"arrow": 1, "one_number": 0, "two_numbers": 2}[mode]
        self.pairs = pairs
        self.bags = bags
        self.nu = nu
        self.lam = lam
        self.K = K
        self.Kp = Kp
        self.rounds = rounds
        self.patience = patience
        self.floor = floor
        self.minleaf = minleaf
        self.max_pairs = max_pairs
        self.seed = seed
        self.criterion = criterion
        self.kn, self.kpn = knots, pair_knots
        self.grid, self.ratio, self.tune = smooth, smooth_ratio, tune_bags

    def _boost(self, Z, y, tr, va, a0, s0):
        nb, kind, kb = self.B.shape()
        return boost(
            Z,
            nb,
            kind,
            kb,
            y,
            np.ones(len(y)),
            tr,
            va,
            self.mode,
            self.nu,
            self.lam,
            self.rounds,
            self.patience,
            self.floor,
            self.minleaf,
            self.c,
            a0,
            s0,
        )

    def _steps(self, X, y):
        """step curves: single variables, ranking of the pairs, selection of the number of pairs"""
        n, d = X.shape
        Z = self.B.map(X)
        nb = self.B.shape()[0]
        z = np.zeros((d, nb.max()))
        F = [self._boost(Z, y, self.tr[b], self.val[b], z, z) for b in range(self.bags)]
        self.path = [float(np.mean([f[2] for f in F]))]
        if self.pairs and d > 1:
            c = self.B.coarse(X)
            nc = np.array([len(e) + 1 for e in self.B.ep])
            g = np.zeros((d, d))
            i = np.arange(d)
            for b in range(self.bags):
                g += pair_gains(
                    c,
                    nc,
                    y,
                    np.ones(n),
                    F[b][0][i, Z].sum(1),
                    self.c + F[b][1][i, Z].sum(1),
                    self.tr[b],
                    self.mode,
                    self.lam,
                    self.minleaf,
                )
            o = np.argsort(-g, axis=None)
            o = [(int(q // d), int(q % d)) for q in o if g.flat[q] > 0][: self.max_pairs]
            best = (self.path[0], [], F)
            for k in sorted({min(len(o), q) for q in (max(1, (d + 1) // 2), d, 2 * d)} - {0}):
                self.B.pairs = o[:k]
                Zp = self.B.map(X)
                nb = self.B.shape()[0]
                H = []
                for b in range(self.bags):
                    a0 = np.zeros((len(nb), nb.max()))
                    s0 = a0.copy()
                    q = F[b][0]
                    a0[:d, : q.shape[1]] = q
                    s0[:d, : q.shape[1]] = F[b][1]
                    H.append(self._boost(Zp, y, self.tr[b], self.val[b], a0, s0))
                v = float(np.mean([f[2] for f in H]))
                self.path.append(v)
                if v < best[0] * 0.999:
                    best = (v, list(o[:k]), H)
                else:
                    break
            self.B.pairs, F = best[1], best[2]
        self.step = [(f[0], f[1]) for f in F]
        self.stepm = tuple((np.mean([f[i] for f in F], 0) for i in (0, 1)))

    def _curves(self, X, y):
        """smooth curves: selection of the two smoothness penalties and fit"""
        n = len(y)
        self.C = smooth_curves.Basis(X, self.B.pairs, self.kn, self.kpn)
        Q, V = self.C.map(X)
        QV = [(Q[v], V[v]) for v in self.val]

        def one(la, ls, b, th0=None, it=300):
            w = np.ones(n)
            w[self.val[b]] = 0
            th = smooth_curves.solve(self.C, Q, V, y, w, la, ls, self.mode, th0, it, self.floor)
            a, t = smooth_curves.terms(self.C, th, *QV[b])
            return self._loss(y[self.val[b]], a.sum(1), th[-1] + t.sum(1)), th

        rt = self.ratio if self.mode else (1.0,)
        L = {
            (la, la * r): float(np.mean([one(la, la * r, b, None, 150)[0] for b in range(self.tune)]))
            for la in self.grid
            for r in rt
        }
        self.smooth = min(L, key=L.get)
        self.cur = [one(*self.smooth, b)[1] for b in range(self.bags)]
        self.curm = np.mean(self.cur, 0)

    def _loss(self, y, A, S):
        mu, P = self._read(A, S)
        return np.mean((y - mu) ** 2) if self.mode == 0 else np.mean(crps_gauss(y, mu, P ** (-0.5)))

    def _read(self, A, S):
        return (
            (A / S, S)
            if self.mode == 1
            else (A, np.exp(np.clip(S, -LIM, LIM))) if self.mode == 2 else (A, np.ones(len(A)))
        )

    def _diagrams(self, X, b=None):
        """push and evidence of every term, and the starting value of S, for both kinds of curves"""
        Z = self.B.map(X)
        i = np.arange(Z.shape[1])
        a, t = self.stepm if b is None else self.step[b]
        th = self.curm if b is None else self.cur[b]
        ca, ct = smooth_curves.terms(self.C, th, *self.C.map(X))
        return a[i, Z], t[i, Z], self.c, ca, ct, th[-1]

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.m0, self.s0 = y.mean(), y.std() + 1e-12
        y = (y - self.m0) / self.s0
        n, d = X.shape
        r = np.random.RandomState(self.seed)
        self.c = 1.0 if self.mode == 1 else 0.0
        self.B = Bins(X, self.K, self.Kp)
        self.val, self.tr = [], []
        for b in range(self.bags):
            p = r.permutation(n)
            k = max(5, int(0.15 * n))
            self.val.append(np.sort(p[:k]))
            self.tr.append(np.sort(p[k:]))
        self._steps(X, y)
        self._curves(X, y)
        G = np.linspace(0, 1, 11)
        H = [self._diagrams(X[v], b) for b, v in enumerate(self.val)]
        mix = lambda h, g: (
            (1 - g) * h[0].sum(1) + g * h[3].sum(1),
            (1 - g) * (h[2] + h[1].sum(1)) + g * (h[5] + h[4].sum(1)),
        )
        self.weight_path = [
            float(np.mean([self._loss(y[v], *mix(h, g)) for h, v in zip(H, self.val)])) for g in G
        ]
        self.g = float(G[int(np.argmin(self.weight_path))])
        self.kap = {}
        for k, g in (("both", self.g), ("step", 0.0), ("smooth", 1.0)):
            q = [self._read(*mix(h, g)) for h in H]
            mu, P = np.concatenate([u for u, _ in q]), np.concatenate([p for _, p in q])
            yy = np.concatenate([y[v] for v in self.val])
            self.kap[k] = (
                crps_scale(yy, mu, P ** (-0.5))
                if self.criterion == "crps"
                else np.sqrt(np.mean(P * (yy - mu) ** 2))
            ) ** (-2)
        self.kappa = self.kap["both"]
        return self

    def total(self, X, part="both"):
        """the sums A and S before scaling"""
        h = self._diagrams(np.asarray(X, float))
        g = dict(both=self.g, step=0.0, smooth=1.0)[part]
        return (
            (1 - g) * h[0].sum(1) + g * h[3].sum(1),
            (1 - g) * (h[2] + h[1].sum(1)) + g * (h[5] + h[4].sum(1)),
        )

    def predict_dist(self, X, part="both"):
        mu, P = self._read(*self.total(X, part))
        return self.m0 + self.s0 * mu, self.s0 * (self.kap[part] * P) ** (-0.5)

    def predict(self, X):
        return self.predict_dist(X)[0]

    def arrows(self, X):
        """evidence and push of every term for every sample after scaling, and the starting evidence"""
        a, t, c, ca, ct, cc = self._diagrams(np.asarray(X, float))
        g, k = self.g, self.kappa
        return k * ((1 - g) * t + g * ct), k * ((1 - g) * a + g * ca), k * ((1 - g) * c + g * cc)
