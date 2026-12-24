"""Further comparison methods.

usage: python further_methods.py NAME    NAME: ebm_more_pairs, tabpfn or catboost_two_stage
"""

import os, sys
import numpy as np
from data_sets import split, TABBENCH, CTR23
from arrowsum import crps_scale
from analyses import save
from results_io import RESULTS as OUT
from comparison_methods import validation_split


def ebm_more_pairs(a, y, b, seed):
    """EBM and EBM-V with 14 bagged models and up to five times as many pairs as variables"""
    from interpret.glassbox import ExplainableBoostingRegressor as E
    from sklearn.model_selection import KFold

    e = np.zeros(len(y))
    kw = dict(random_state=seed, n_jobs=1)
    for t, v in KFold(3, shuffle=True, random_state=seed).split(a):
        e[v] = y[v] - E(outer_bags=2, **kw).fit(a[t], y[t]).predict(a[v])
    l = np.log(e**2 + 0.001 * np.mean(e**2))
    g = E(interactions=0, **kw).fit(a, l)
    q = np.zeros(len(y))
    for t, v in KFold(3, shuffle=True, random_state=seed + 1).split(a):
        q[v] = E(interactions=0, outer_bags=2, **kw).fit(a[t], l[t]).predict(a[v])
    k = crps_scale(e, 0.0, np.exp(q / 2))
    mu = E(**kw).fit(a, y).predict(b)
    return {
        "EBM, more pairs": (mu, np.full(len(b), crps_scale(e, 0.0, np.ones(len(y))))),
        "EBM-V, more pairs": (mu, k * np.exp(g.predict(b) / 2)),
    }


def tabpfn(a, y, b, seed):
    """TabPFN v2 (the environment variable TABPFN_CKPT gives the file with the weights)"""
    from tabpfn import TabPFNRegressor as T

    def f(a, y, b):
        m = T(
            model_path=os.environ["TABPFN_CKPT"],
            n_estimators=4,
            random_state=seed,
            ignore_pretraining_limits=True,
        ).fit(a, y)
        o = m.predict(b, output_type="full")
        mu = np.asarray(o["mean"], float)
        c, l = o["criterion"], o["logits"]
        return mu, np.sqrt(np.maximum(np.asarray(c.variance(l).detach().cpu(), float), 1e-10)).ravel()

    t, v = validation_split(len(y), seed)
    mu, sd = f(a[t], y[t], a[v])
    k = crps_scale(y[v], mu, sd)
    mu, sd = f(a, y, b)
    return {"TabPFN": (mu, k * sd)}


def catboost_two_stage(a, y, b, seed):
    """CatBoost for the mean and a second CatBoost for the logarithm of the squared cross-validated error"""
    from catboost import CatBoostRegressor as C
    from sklearn.model_selection import KFold

    def fit(a, y, k):
        t, v = validation_split(len(y), k)
        m = C(
            iterations=2000,
            learning_rate=0.05,
            random_seed=seed,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        ).fit(a[t], y[t], eval_set=(a[v], y[v]), early_stopping_rounds=100)
        return C(
            iterations=max(20, int(m.tree_count_)),
            learning_rate=0.05,
            random_seed=seed,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        ).fit(a, y)

    e = np.zeros(len(y))
    for t, v in KFold(3, shuffle=True, random_state=seed).split(a):
        e[v] = y[v] - fit(a[t], y[t], seed).predict(a[v])
    l = np.log(e**2 + 0.001 * np.mean(e**2))
    q = np.zeros(len(y))
    for t, v in KFold(3, shuffle=True, random_state=seed + 1).split(a):
        q[v] = fit(a[t], l[t], seed).predict(a[v])
    k = crps_scale(e, 0.0, np.exp(q / 2))
    mu = fit(a, y, seed).predict(b)
    return {"Two-stage CatBoost": (mu, k * np.exp(fit(a, l, seed).predict(b) / 2))}


if __name__ == "__main__":
    fit = dict(ebm_more_pairs=ebm_more_pairs, tabpfn=tabpfn, catboost_two_stage=catboost_two_stage)[
        sys.argv[1]
    ]
    for name in TABBENCH + CTR23:
        a, b, c, d = split(name, 0)
        if sys.argv[1] == "ebm_more_pairs" and a.size > 31500:
            continue
        o = {
            f"{k}|{q}": np.asarray(v, np.float32)
            for k, u in fit(a, c, b, 0).items()
            for q, v in zip(("mu", "sd"), u)
        }
        save(
            os.path.join(OUT, "further_methods", f"{name}__0__{sys.argv[1]}.npz"),
            y=np.asarray(d, np.float32),
            **o,
        )
