"""Experiments.

usage: python analyses.py NAME
NAME: benchmark, simulations, curve_error, initial_values, missing_values, sites, sample_size,
      house_prices or neighboring_houses

The results are saved in the folder results/NAME.
"""

import os, sys
import numpy as np
from data_sets import split, table, TABBENCH, CTR23
from results_io import RESULTS as OUT
from arrowsum import ArrowSum, crps_gauss, crps_scale

SEEDS = (0, 1)
RELATED_MODELS = {
    "ArrowSum": {},
    "One number, with pairs": dict(mode="one_number"),
    "Two numbers, with pairs": dict(mode="two_numbers"),
    "Arrow": dict(pairs=False),
    "One number": dict(mode="one_number", pairs=False),
    "Two numbers": dict(mode="two_numbers", pairs=False),
}


def save(path, **k):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **k)


def benchmark():
    """predictions of all methods for two random splits of the 43 data sets"""
    from comparison_methods import ALL

    for sd in SEEDS:
        for n in TABBENCH + CTR23:
            p = os.path.join(OUT, "benchmark", f"{n}__{sd}.npz")
            if os.path.exists(p):
                continue
            a, b, c, d = split(n, sd)
            o = {"outcome": d}
            for k in RELATED_MODELS:
                m = ArrowSum(seed=sd, **RELATED_MODELS[k]).fit(a, c)
                o[k + "|mean"], o[k + "|sd"] = m.predict_dist(b)
                if k == "ArrowSum":
                    o.update(weight=m.g, scale=m.kappa, pairs=len(m.B.pairs))
                    for h in ("step", "smooth"):
                        o[f"ArrowSum, {h} curves only|mean"], o[f"ArrowSum, {h} curves only|sd"] = (
                            m.predict_dist(b, h)
                        )
            for k, f in ALL.items():
                if k == "EBM":
                    (o["EBM|mean"], o["EBM|sd"]), (o["EBM-V|mean"], o["EBM-V|sd"]) = f(a, c, b, sd)
                elif f is not None:
                    o[k + "|mean"], o[k + "|sd"] = f(a, c, b, sd)
            save(p, **{k: np.asarray(v, np.float32) for k, v in o.items()})


def random_curve(r, k=3, amp=1.0):
    """random smooth function on [0, 1] with mean zero and standard deviation amp"""
    c = r.randn(2, k) / np.arange(1, k + 1) ** 0.7
    z = np.linspace(0, 1, 400)
    g = lambda x: sum(
        (c[0, j] * np.sin(np.pi * (j + 1) * x) + c[1, j] * np.cos(np.pi * (j + 1) * x) for j in range(k))
    )
    q = g(z)
    m, v = q.mean(), q.std()
    return lambda x: amp * (g(x) - m) / v


def true_model(kind, seed, d=5):
    """true mean and standard deviation of a simulated model as functions of the variables"""
    r = np.random.RandomState(1000 + seed)
    f = [random_curve(r) for _ in range(d)]
    g = [random_curve(r) for _ in range(d)]
    if kind == "one_number":
        return lambda X: (sum((q(X[:, j]) for j, q in enumerate(f))), np.full(len(X), 0.7 * np.sqrt(d)))
    if kind == "two_numbers":
        return lambda X: (
            sum((q(X[:, j]) for j, q in enumerate(f))),
            0.7 * np.sqrt(d) * np.exp(-0.5 * sum((0.45 * q(X[:, j]) for j, q in enumerate(g)))),
        )
    ev = [lambda x, q=q: np.exp(1.1 * q(x)) * 0.5 for q in g]
    where = [lambda x, q=q: 1.6 * q(x) for q in f]

    def w(X):
        S = 0.15 + sum((e(X[:, j]) for j, e in enumerate(ev)))
        return sum((e(X[:, j]) * u(X[:, j]) for j, (e, u) in enumerate(zip(ev, where)))) / S, S ** (-0.5)

    w.push = [lambda x, e=e, u=u: e(x) * u(x) for e, u in zip(ev, where)]
    w.evidence = ev
    w.start = 0.15
    return w


def sample(w, n, seed, d=5):
    """random sample from a true model"""
    r = np.random.RandomState(seed)
    X = r.rand(n, d)
    mu, sd = w(X)
    return X, mu + sd * r.randn(n), mu, sd


def simulations(reps=20, n=1000):
    """the one-number, two-number and arrow models fitted to data from each of the three models"""
    for rep in range(int(reps)):
        p = os.path.join(OUT, "simulations", f"rep{rep}.npz")
        if os.path.exists(p):
            continue
        o = {}
        for w in ("one_number", "two_numbers", "arrow"):
            W = true_model(w, rep)
            X, y, _, _ = sample(W, n, rep)
            Xt, yt, mt, st = sample(W, 20000, 9000 + rep)
            for k in ("one_number", "two_numbers", "arrow"):
                mu, sd = ArrowSum(mode=k, pairs=False, seed=rep).fit(X, y).predict_dist(Xt)
                o[f"{w}|{k}|crps"] = (crps_gauss(yt, mu, sd).mean() / crps_gauss(yt, mt, st).mean() - 1) * 100
                o[f"{w}|{k}|r2"] = np.mean((mu - mt) ** 2) / np.var(mt)
                o[f"{w}|{k}|sd"] = np.mean(np.abs(np.log(sd / st)))
        save(p, **o)


def curve_error(reps=10):
    """error of the fitted push and evidence curves for different numbers of training samples"""
    g = np.linspace(0.02, 0.98, 97)
    for n in (250, 500, 1000, 2000, 4000, 8000, 16000):
        for rep in range(int(reps)):
            p = os.path.join(OUT, "curve_error", f"n{n}_rep{rep}.npz")
            if os.path.exists(p):
                continue
            W = true_model("arrow", rep)
            X, y, _, _ = sample(W, n, 50 + rep)
            m = ArrowSum(pairs=False, seed=rep).fit(X, y)
            G = np.repeat(g[:, None], X.shape[1], 1)
            S, A, _ = m.arrows(G)
            S, A = S / m.s0**2, m.m0 * S / m.s0**2 + A / m.s0
            Ts, Ta = np.stack([e(g) for e in W.evidence], 1), np.stack([e(g) for e in W.push], 1)
            c = lambda q: q - q.mean(0)
            save(
                p,
                S=S,
                A=A,
                Ts=Ts,
                Ta=Ta,
                g=g,
                es=np.sqrt(np.mean(c(S - Ts) ** 2) / np.mean(c(Ts) ** 2)),
                ea=np.sqrt(np.mean(c(A - Ta) ** 2) / np.mean(c(Ta) ** 2)),
                n=n,
            )


def initial_values(starts=20):
    """smooth curves fitted from different random initial values"""
    import smooth_curves

    for name in (
        "concrete_compressive_strength",
        "airfoil_self_noise",
        "MiamiHousing2016",
        "abalone",
        "Bike_Sharing_Demand",
        "space_ga",
        "sulfur",
        "kin8nm",
        "socmob",
        "QSAR_fish_toxicity",
        "energy_efficiency",
        "houses",
    ):
        p = os.path.join(OUT, "initial_values", name + ".npz")
        if os.path.exists(p):
            continue
        a, b, c, d = split(name, 0)
        B = smooth_curves.Basis(a, [], 10, 6)
        Q, V = B.map(a)
        Qb, Vb = B.map(b)
        w = np.ones(len(c))
        o = {}
        for lab, mode in (("arrow", 1), ("two_numbers", 2)):
            F, P = [], []
            for q in range(int(starts)):
                r = np.random.RandomState(q)
                th = np.r_[
                    r.randn(B.P),
                    np.abs(r.randn(B.P)) if mode == 1 else r.randn(B.P),
                    1.0 if mode == 1 else 0.0,
                ]
                tr = []
                th = smooth_curves.solve(B, Q, V, c, w, 1e-4, 1e-4, mode, th, 60000, 0.05, tr)
                x, t = smooth_curves.terms(B, th, Qb, Vb)
                F.append(tr)
                T = th[-1] + t.sum(1)
                P.append(x.sum(1) / T if mode == 1 else x.sum(1))
            o[lab + "_loss"] = np.array([t[-1] for t in F])
            o[lab + "_deviation"] = np.std(P, 0)
        save(p, **o)


def sites():
    """combination of models from several sites"""
    big = [n for n in TABBENCH + CTR23 if len(table(n)[1]) >= 2200]
    for name in big:
        p = os.path.join(OUT, "sites", name + ".npz")
        if os.path.exists(p):
            continue
        a, b, c, d = split(name, 0)
        k = a.shape[1]
        o = {}
        r = np.random.RandomState(0).permutation(len(c))
        part = np.array_split(r, 8)
        M = {
            m: [ArrowSum(mode=m, seed=q, max_pairs=k).fit(a[i], c[i]) for q, i in enumerate(part)]
            for m in ("arrow", "one_number")
        }
        for q in (1, 2, 4, 8):
            for m in M:
                R = []
                Z = [x.predict_dist(b) for x in M[m]]
                for s in range(8 // q if q < 8 else 1):
                    z = Z[s * q : (s + 1) * q]
                    P = np.array([1 / v**2 for _, v in z])
                    U = np.array([u for u, _ in z])
                    mu, sd = (
                        ((P * U).sum(0) / P.sum(0), P.mean(0) ** (-0.5))
                        if m == "arrow"
                        else (U.mean(0), np.sqrt(np.mean([v**2 for _, v in z], 0)))
                    )
                    R.append(
                        (
                            crps_gauss(d, mu, sd).mean(),
                            1 - np.mean((d - mu) ** 2) / np.var(d),
                            np.mean(np.abs(d - mu) < 1.6448536 * sd),
                        )
                    )
                o[f"{m}|{q}"] = np.mean(R, 0)
            i = np.concatenate(part[:q])
            mu, sd = ArrowSum(seed=0, max_pairs=k).fit(a[i], c[i]).predict_dist(b)
            o[f"pooled|{q}"] = np.array(
                [
                    crps_gauss(d, mu, sd).mean(),
                    1 - np.mean((d - mu) ** 2) / np.var(d),
                    np.mean(np.abs(d - mu) < 1.6448536 * sd),
                ]
            )
        save(p, **o)


def missing_values():
    """missing values in the test samples"""
    from comparison_methods import _catboost_v, _ngboost, validation_split

    for name in TABBENCH + CTR23:
        p = os.path.join(OUT, "missing_values", name + ".npz")
        if os.path.exists(p):
            continue
        a, b, c, d = split(name, 0)
        med = np.median(a, 0)
        t, v = validation_split(len(c), 0)
        o = {}
        m = ArrowSum(seed=0).fit(a, c)
        q = ArrowSum(mode="one_number", seed=0).fit(a, c)
        T = [(j,) for j in range(a.shape[1])] + list(m.B.pairs)
        Tn = [(j,) for j in range(a.shape[1])] + list(q.B.pairs)
        S0, A0, c0 = m.arrows(a)
        Sn, An, cn = q.arrows(a)
        B = {}
        for k, f in (("CatBoost-V", _catboost_v), ("NGBoost", _ngboost)):
            g, st = f(a[t], c[t], 0, (a[v], c[v]), None)
            mu, sd = g(a[v])
            B[k] = (g, crps_scale(c[v], np.ravel(mu), np.ravel(sd)))
        for f in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
            M = np.random.RandomState(7).rand(*b.shape) < f
            X = np.where(M, med, b)
            P = {}
            G = np.stack([M[:, list(u)].any(1) for u in T], 1)
            S, A, _ = m.arrows(X)
            S = c0 + np.where(G, S0.min(0), S).sum(1)
            P["ArrowSum"] = (m.m0 + m.s0 * np.where(G, A0.mean(0), A).sum(1) / S, m.s0 * S ** (-0.5))
            P["ArrowSum, median imputation"] = m.predict_dist(X)
            G = np.stack([M[:, list(u)].any(1) for u in Tn], 1)
            _, A, _ = q.arrows(X)
            P["One number, median imputation"] = q.predict_dist(X)
            P["One number, added variance"] = (
                q.m0 + q.s0 * np.where(G, An.mean(0), A).sum(1) / q.kappa,
                q.s0 * np.sqrt(1 / q.kappa + (G * An.var(0)).sum(1) / q.kappa**2),
            )
            for k, (g, u) in B.items():
                mu, sd = g(X)
                P[k] = (mu, u * sd)
            for k, (mu, sd) in P.items():
                o[f"{k}|{f}"] = np.array(
                    [
                        crps_gauss(d, mu, sd).mean(),
                        1 - np.mean((d - mu) ** 2) / np.var(d),
                        np.mean(np.abs(d - mu) < 1.6448536 * sd),
                        np.median(sd),
                    ]
                )
        save(p, **o)


def sample_size():
    """CRPS for different numbers of training samples"""
    from comparison_methods import ALL

    for name in [n for n in TABBENCH + CTR23 if len(table(n)[1]) >= 12000 and split(n, 0)[0].shape[1] <= 16]:
        for n in (100, 200, 400, 800, 1600, 3200, 6400):
            p = os.path.join(OUT, "sample_size", f"{name}__{n}.npz")
            if os.path.exists(p):
                continue
            a, b, c, d = split(name, 0, 6400, 2000)
            a, c = a[:n], c[:n]
            j = a.std(0) > 0
            o = {}
            for k in ("ArrowSum", "One number, with pairs", "EBM", "CatBoost", "CatBoost-V", "NGBoost"):
                if k in RELATED_MODELS:
                    mu, sd = ArrowSum(seed=0, **RELATED_MODELS[k]).fit(a[:, j], c).predict_dist(b[:, j])
                else:
                    q = ALL[k](a[:, j], c, b[:, j], 0)
                    mu, sd = q[0] if k == "EBM" else q
                o[k + "|crps"], o[k + "|r2"] = (
                    crps_gauss(d, mu, sd).mean(),
                    1 - np.mean((d - mu) ** 2) / np.var(d),
                )
            save(p, **o)


def house_prices():
    """house sales in Miami-Dade County"""
    p = os.path.join(OUT, "house_prices", "miami_dade.npz")
    if os.path.exists(p):
        return
    a, b, c, d, q = split("MiamiHousing2016", 0, 5000, 8932, names=True)
    o = {}
    for lab, k in (
        ("one_term", dict(pairs=False)),
        ("one_number", dict(mode="one_number", pairs=False)),
        ("with_pairs", {}),
    ):
        m = ArrowSum(seed=0, **k).fit(a, c)
        mu, sd = m.predict_dist(b)
        S, A, c0 = m.arrows(b)
        Sa, Aa, _ = m.arrows(a)
        o.update({lab + "_mu": mu, lab + "_sd": sd, lab + "_terms": S.shape[1]})
        if lab == "one_number":
            continue
        o.update(
            {
                lab + "_S": S,
                lab + "_A": A,
                lab + "_c": c0,
                lab + "_Smin": Sa.min(0),
                lab + "_Amean": Aa.mean(0),
                lab + "_m0": m.m0,
                lab + "_s0": m.s0,
            }
        )
        if lab != "with_pairs":
            G = np.stack(
                [np.linspace(*np.quantile(a[:, j], [0.005, 0.995]), 200) for j in range(a.shape[1])], 1
            )
            g = m.arrows(G)
            o.update({lab + "_gS": g[0], lab + "_gA": g[1], "grid": G})
    save(
        p,
        X=b.astype(np.float32),
        Xa=a.astype(np.float32),
        y=d,
        ya=c,
        cols=np.array(q["cols"]),
        mean=q["mean"],
        scale=q["sd"],
        **{k: np.asarray(v, np.float32) if np.ndim(v) else v for k, v in o.items()},
    )


def neighboring_houses():
    """price differences between neighboring houses with different living areas"""
    from scipy.spatial import cKDTree

    p = os.path.join(OUT, "neighboring_houses", "miami_dade.npz")
    if os.path.exists(p):
        return
    a, b, c, d, q = split("MiamiHousing2016", 0, 5000, 8932, names=True)
    k = q["cols"]
    J, G, Lo = k.index("TOT_LVG_AREA"), k.index("age"), k.index("LND_SQFOOT")
    M = {m: ArrowSum(seed=0, mode=m, pairs=False).fit(a, c) for m in ("arrow", "one_number")}
    km = np.c_[b[:, k.index("LONGITUDE")] * np.cos(np.deg2rad(25.7)), b[:, k.index("LATITUDE")]] * 111.2
    tree = cKDTree(km)
    S, A, c0 = M["arrow"].arrows(b)
    rest = c0 + S.sum(1) - S[:, J]
    pr = {m: v.predict(b) for m, v in M.items()}
    o = {}
    for lab, rad, lo, hi, age, lot in (
        ("main_text", 0.5, 600, 1500, 5, 0.25),
        ("distance_300_m", 0.3, 600, 1500, 5, 0.25),
        ("distance_1_km", 1.0, 600, 1500, 5, 0.25),
        ("area_300_to_800", 0.5, 300, 800, 5, 0.25),
        ("more_similar", 0.5, 600, 1500, 3, 0.15),
    ):
        P = np.array(sorted(tree.query_pairs(rad)))
        w = b[P[:, 1], J] < b[P[:, 0], J]
        P[w] = P[w][:, ::-1]
        i, j = P.T
        e = b[j, J] - b[i, J]
        w = (
            (e >= lo)
            & (e <= hi)
            & (np.abs(b[i, G] - b[j, G]) <= age)
            & (np.abs(np.log(b[i, Lo] / b[j, Lo])) < lot)
        )
        i, j, e = i[w], j[w], e[w] / 1000
        o.update(
            {
                f"{lab}|reach": (rest[i] + rest[j]) / 2,
                f"{lab}|observed": (d[j] - d[i]) * q["sd"] / e,
                f"{lab}|map_square": np.floor(km[i, 0] / 2) * 10000 + np.floor(km[i, 1] / 2),
                f"{lab}|houses": len(set(i) | set(j)),
                **{f"{lab}|{m}": (v[j] - v[i]) * q["sd"] / e for m, v in pr.items()},
            }
        )
    save(p, **o)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
