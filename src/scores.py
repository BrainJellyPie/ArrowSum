"""Scores of all methods and paired tests. Writes scores.csv, summary.csv and tests.csv."""

import os, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, norm
from arrowsum import crps_gauss, nll_gauss
from results_io import RESULTS as OUT
from method_names import INTERPRETABLE, BLACK_BOX

LEV = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])


def scores(y, mu, sd):
    """scores of one set of predictions"""
    y, mu, sd = [np.asarray(v, float) for v in (y, mu, sd)]
    e = y - mu
    z = np.abs(e) / sd
    r = np.sqrt(np.mean(e**2))
    o = np.argsort(sd, kind="stable")
    h = o[: len(o) // 2]
    c = [np.mean(z < norm.ppf(0.5 + q / 2)) for q in LEV]
    varies = np.ptp(sd) > 1e-6 * sd.mean()
    return dict(
        r2=1 - np.mean(e**2) / np.var(y),
        rmse=r,
        crps=crps_gauss(y, mu, sd).mean(),
        nll=nll_gauss(y, mu, sd).mean(),
        cover=np.mean(np.abs(np.array(c) - LEV)),
        cov90=c[4],
        width90=2 * 1.6448536 * sd.mean(),
        rho=spearmanr(sd, np.abs(e))[0] if varies else 0.0,
        half=np.sqrt(np.mean(e[h] ** 2)) / r if varies else 1.0,
        **{f"c{int(100 * q)}": v for q, v in zip(LEV, c)},
    )


def load():
    """scores of all predictions"""
    R = []
    for p in sorted(glob.glob(os.path.join(OUT, "benchmark", "*.npz"))):
        n, s = os.path.basename(p)[:-4].split("__")
        z = np.load(p)
        for m in [k[:-5] for k in z.files if k.endswith("|mean")]:
            R.append(
                dict(data=n, seed=int(s), method=m, **scores(z["outcome"], z[m + "|mean"], z[m + "|sd"]))
            )
            R[-1].update(
                dict(weight=float(z["weight"]), npairs=int(z["pairs"]), kappa=float(z["scale"]))
                if m == "ArrowSum"
                else {}
            )
    return pd.DataFrame(R)


def holm(p):
    """P values with Holm adjustment"""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    m = 0.0
    for i, k in enumerate(o):
        m = max(m, min(1.0, (len(p) - i) * p[k]))
        q[k] = m
    return q


def main():
    D = load()
    D.to_csv(os.path.join(OUT, "scores.csv"), index=False)
    full = D.groupby(["data", "seed"]).method.nunique()
    ok = full[full == full.max()].index
    E = D.set_index(["data", "seed"]).loc[ok].reset_index()
    T = E.groupby(["data", "method"]).mean(numeric_only=True).reset_index()
    comp = ["ArrowSum"] + INTERPRETABLE + BLACK_BOX
    P = {
        k: T.pivot(index="data", columns="method", values=k)
        for k in ("crps", "r2", "nll", "cover", "rho", "half", "cov90", "rmse", "width90")
    }
    S = pd.DataFrame({k: v.mean() for k, v in P.items()})
    S["r2_median"] = P["r2"].median()
    S["rank_crps"] = P["crps"][comp].rank(axis=1).mean()
    S["rank_r2"] = P["r2"][comp].rank(axis=1, ascending=False).mean()
    S["rank_nll"] = P["nll"][comp].rank(axis=1).mean()
    S["ratio"] = np.exp(np.log(P["crps"]).sub(np.log(P["crps"]["ArrowSum"]), axis=0).mean())
    W = []
    for k, sg in (("crps", 1), ("r2", -1), ("nll", 1)):
        A = P[k]
        L = [m for m in comp if m != "ArrowSum"]
        p = [wilcoxon(A["ArrowSum"], A[m]).pvalue for m in L]
        for m, a, b in zip(L, p, holm(p)):
            d = sg * (A[m] - A["ArrowSum"])
            W.append(
                dict(
                    score=k,
                    method=m,
                    wins=int((d > 0).sum()),
                    losses=int((d < 0).sum()),
                    diff=float(d.mean()),
                    median=float(d.median()),
                    p=a,
                    holm=b,
                )
            )
        L = [m for m in A if m not in comp]
        for m in L:
            d = sg * (A[m] - A["ArrowSum"])
            W.append(
                dict(
                    score=k,
                    method=m,
                    wins=int((d > 0).sum()),
                    losses=int((d < 0).sum()),
                    diff=float(d.mean()),
                    median=float(d.median()),
                    p=wilcoxon(A["ArrowSum"], A[m]).pvalue,
                    holm=np.nan,
                )
            )
    W = pd.DataFrame(W)
    S.sort_values("ratio").to_csv(os.path.join(OUT, "summary.csv"))
    W.to_csv(os.path.join(OUT, "tests.csv"), index=False)
    return D, T, P, S, W


if __name__ == "__main__":
    main()
