"""Comparison methods.

Every method returns the mean and the standard deviation of a normal distribution for each
test sample. The validation samples determine the length of the training and one common
factor of the standard deviation.
"""

import os
import numpy as np
from arrowsum import crps_scale

EXT = os.environ.get("ARROWSUM_EXTERNAL", os.path.join("..", "ext"))


def validation_split(n, seed):
    """85% of the samples for the fit and 15% for the validation"""
    p = np.random.RandomState(seed + 77).permutation(n)
    k = max(5, int(0.15 * n))
    return np.sort(p[k:]), np.sort(p[:k])


def constant_variance(make):
    """method that predicts a single value, with one constant standard deviation"""

    def f(a, y, b, seed):
        t, v = validation_split(len(y), seed)
        m = make(seed).fit(a[t], y[t])
        s = crps_scale(y[v], np.ravel(m.predict(a[v])), np.ones(len(v)))
        m = make(seed).fit(a, y)
        return np.ravel(m.predict(b)), np.full(len(b), s)

    return f


def with_variance(fit):
    """method that predicts a mean and a variance"""

    def f(a, y, b, seed):
        t, v = validation_split(len(y), seed)
        p, st = fit(a[t], y[t], seed, (a[v], y[v]), None)
        mu, sd = p(a[v])
        k = crps_scale(y[v], np.ravel(mu), np.ravel(sd))
        p, _ = fit(a, y, seed, None, st)
        mu, sd = p(b)
        return np.ravel(mu), k * np.ravel(sd)

    return f


def ridge(seed):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))


def tree(seed):
    from sklearn.model_selection import GridSearchCV
    from sklearn.tree import DecisionTreeRegressor as T

    return GridSearchCV(T(random_state=seed), dict(max_leaf_nodes=[8, 16, 32, 64]), cv=3)


def figs(seed):
    import imodels

    return imodels.FIGSRegressor(max_rules=24)


def hstree(seed):
    import imodels
    from sklearn.tree import DecisionTreeRegressor as T

    return imodels.HSTreeRegressorCV(estimator_=T(max_leaf_nodes=32, random_state=seed))


def rulefit(seed):
    import imodels

    return imodels.RuleFitRegressor(max_rules=60, random_state=seed)


class SplineGAM:
    """generalized additive model with splines"""

    def fit(self, X, y):
        from pygam import LinearGAM, s as sp

        self.l, self.h = X.min(0), X.max(0)
        T = None
        for j in range(X.shape[1]):
            k = min(20, max(5, len(np.unique(X[:, j]))))
            q = sp(j, n_splines=k)
            T = q if T is None else T + q
        best = None
        for lam in np.logspace(-2, 4, 7):
            m = LinearGAM(T, lam=lam).fit(X, y)
            g = m.statistics_["GCV"]
            if best is None or g < best[0]:
                best = (g, m)
        self.m = best[1]
        return self

    def predict(self, X):
        return self.m.predict(np.clip(X, self.l, self.h))


def ebm_no_pairs(a, y, b, seed):
    """EBM without pairs of variables"""
    from interpret.glassbox import ExplainableBoostingRegressor as E

    q = dict(random_state=seed, n_jobs=1, interactions=0)
    t, v = validation_split(len(y), seed)
    s = crps_scale(y[v], E(outer_bags=4, **q).fit(a[t], y[t]).predict(a[v]), np.ones(len(v)))
    return E(outer_bags=8, **q).fit(a, y).predict(b), np.full(len(b), s)


def ebm_with_pairs(a, y, b, seed):
    """EBM with as many pairs as variables, and EBM-V with a second EBM for the variance"""
    from interpret.glassbox import ExplainableBoostingRegressor as E
    from sklearn.model_selection import KFold

    e = np.zeros(len(y))
    kw = dict(random_state=seed, n_jobs=1)
    for t, v in KFold(3, shuffle=True, random_state=seed).split(a):
        e[v] = y[v] - E(outer_bags=2, interactions="1x", **kw).fit(a[t], y[t]).predict(a[v])
    l = np.log(e**2 + 0.001 * np.mean(e**2))
    g = E(interactions=0, outer_bags=8, **kw).fit(a, l)
    q = np.zeros(len(y))
    for t, v in KFold(3, shuffle=True, random_state=seed + 1).split(a):
        q[v] = E(interactions=0, outer_bags=2, **kw).fit(a[t], l[t]).predict(a[v])
    k = crps_scale(e, 0.0, np.exp(q / 2))
    mu = E(outer_bags=8, interactions="1x", **kw).fit(a, y).predict(b)
    return (mu, np.full(len(b), crps_scale(e, 0.0, np.ones(len(y))))), (mu, k * np.exp(g.predict(b) / 2))


def normal_scores(a):
    """transformation of the variables to normal scores"""
    from sklearn.preprocessing import QuantileTransformer

    q = QuantileTransformer(n_quantiles=min(300, len(a)), output_distribution="normal", random_state=0).fit(a)
    return lambda x: np.clip(q.transform(x), -3, 3).astype(np.float32)


def _train(net, loss, Z, y, seed, val, epochs, lr, wd, patience=30, bs=128):
    """training with early stopping"""
    import torch

    torch.manual_seed(seed)
    r = np.random.RandomState(seed)
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Z = torch.tensor(Z)
    Y = torch.tensor(y.astype(np.float32))
    best = (1e18, None, epochs)
    bad = 0
    for e in range(epochs):
        net.train()
        for q in np.array_split(r.permutation(len(Z)), max(1, len(Z) // bs)):
            o.zero_grad()
            l = loss(net(Z[q]), Y[q])
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            o.step()
        if val is not None:
            net.eval()
            with torch.no_grad():
                v = float(loss(net(torch.tensor(val[0])), torch.tensor(val[1].astype(np.float32))))
            if v < best[0] - 1e-5:
                best = (v, {k: t.clone() for k, t in net.state_dict().items()}, e + 1)
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if val is not None:
        net.load_state_dict(best[1])
    net.eval()
    return net, best[2]


def _nets():
    import torch, torch.nn as nn

    class Add(nn.Module):

        def __init__(self, d, k, h=32):
            super().__init__()
            self.a = nn.Parameter(torch.randn(d, h))
            self.b = nn.Parameter(torch.randn(d, h) * 1.5)
            self.c = nn.Parameter(torch.randn(d, h, h) / h**0.5)
            self.e = nn.Parameter(torch.zeros(d, h))
            self.f = nn.Parameter(torch.randn(d, h, k) / h)
            self.g = nn.Parameter(torch.zeros(k))

        def forward(self, x):
            z = torch.relu(x[:, :, None] * self.a + self.b)
            z = torch.relu(torch.einsum("ndh,dhk->ndk", z, self.c) + self.e)
            return torch.einsum("ndh,dhk->nk", z, self.f) + self.g

    class MLP(nn.Module):

        def __init__(self, d, k, h=128):
            super().__init__()
            self.n = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, k))

        def forward(self, x):
            return self.n(x)

    mse = lambda p, y: ((p[:, 0] - y) ** 2).mean()
    nll = lambda p, y: (
        0.5 * p[:, 1].clamp(-9, 9).exp() * (y - p[:, 0]) ** 2 - 0.5 * p[:, 1].clamp(-9, 9)
    ).mean()
    bnll = lambda p, y: (
        (0.5 * p[:, 1].clamp(-9, 9).exp() * (y - p[:, 0]) ** 2 - 0.5 * p[:, 1].clamp(-9, 9))
        * (-0.5 * p[:, 1].clamp(-9, 9)).exp().detach()
    ).mean()
    return Add, MLP, mse, nll, bnll


def neural(kind, bags):
    """NAM, NAMLSS and the deep ensemble"""

    def f(a, y, b, seed):
        import torch

        Add, MLP, mse, nll, bnll = _nets()
        d = a.shape[1]
        M = []
        V = []
        E = []
        for g in range(bags):
            t, v = validation_split(len(y), seed + 1000 * g)
            z = normal_scores(a[t])
            torch.manual_seed(seed + 1000 * g)
            net = MLP(d, 2) if kind == "ensemble" else Add(d, 1 if kind == "nam" else 2)
            net, _ = _train(
                net,
                mse if kind == "nam" else bnll if kind == "ensemble" else nll,
                z(a[t]),
                y[t],
                seed + g,
                (z(a[v]), y[v]),
                300,
                0.003 if kind != "ensemble" else 0.001,
                1e-4,
            )
            with torch.no_grad():
                p, q = net(torch.tensor(z(b))).numpy(), net(torch.tensor(z(a[v]))).numpy()
            va = lambda q: np.ones(len(q)) if kind == "nam" else np.exp(-np.clip(q[:, 1], -9, 9))
            M.append(p[:, 0])
            V.append(va(p))
            E.append((y[v] - q[:, 0], np.sqrt(va(q))))
        k = crps_scale(np.concatenate([e for e, _ in E]), 0.0, np.concatenate([q for _, q in E]))
        mu = np.mean(M, 0)
        return mu, np.sqrt(k**2 * np.mean(V, 0) + (np.var(M, 0) if kind == "ensemble" else 0))

    return f


def nae(a, y, b, seed):
    """neural additive experts, based on the published network"""
    import torch, importlib.util

    sp = importlib.util.spec_from_file_location("nae_model", os.path.join(EXT, "NAE/src/model.py"))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    mod.MultiChannelLinear.forward = (
        lambda m, x: torch.einsum("coi,nci->nco", m.w, x.expand(-1, m.w.shape[0], -1)) + m.b
    )

    class W(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.net = mod.NAE("regression", a.shape[1], 64, 4, 1, C=32, k=2, var_penalty=0.1)
            self.extra = 0

        def forward(self, x):
            r, l = self.net.predict(self.net.encode(x))
            self.extra = l
            return r[:, None]

    t, v = validation_split(len(y), seed)
    z = normal_scores(a[t])
    torch.manual_seed(seed)
    w = W()
    w, _ = _train(
        w,
        lambda p, q: ((p[:, 0] - q) ** 2).mean() + (w.extra if w.training else 0),
        z(a[t]),
        y[t],
        seed,
        (z(a[v]), y[v]),
        60,
        0.001,
        1e-6,
        patience=12,
        bs=256,
    )
    with torch.no_grad():
        mu = np.concatenate([w(q)[:, 0].numpy() for q in torch.split(torch.tensor(z(b)), 500)])
        e = y[v] - w(torch.tensor(z(a[v])))[:, 0].numpy()
    return mu, np.full(len(b), crps_scale(e, 0.0, np.ones(len(e))))


def _catboost_v(a, y, seed, val, st):
    from catboost import CatBoostRegressor as C

    m = C(
        loss_function="RMSEWithUncertainty",
        iterations=st or 2000,
        learning_rate=0.05,
        random_seed=seed,
        thread_count=1,
        verbose=0,
        allow_writing_files=False,
    )
    m.fit(a, y, eval_set=val, early_stopping_rounds=100 if val else None)
    return lambda x: (lambda q: (q[:, 0], np.sqrt(q[:, 1])))(m.predict(x)), max(20, m.tree_count_)


def _ngboost(a, y, seed, val, st):
    from ngboost import NGBRegressor as N

    m = N(n_estimators=st or 1000, learning_rate=0.03, minibatch_frac=0.8, random_state=seed, verbose=False)
    m.fit(a, y, X_val=val[0], Y_val=val[1], early_stopping_rounds=50) if val else m.fit(a, y)
    it = m.best_val_loss_itr if val and m.best_val_loss_itr is not None else None
    return (
        lambda x: (lambda q: (q["loc"], q["scale"]))(m.pred_dist(x, max_iter=it).params),
        max(20, it or 0),
    )


def boosted(lib):
    """LightGBM, XGBoost and CatBoost with a constant variance"""

    def f(a, y, b, seed):
        t, v = validation_split(len(y), seed)

        def mk(n, es):
            if lib == "lightgbm":
                from lightgbm import LGBMRegressor as M

                return M(
                    n_estimators=n,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=10,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    n_jobs=1,
                    verbose=-1,
                    random_state=seed,
                )
            if lib == "xgboost":
                from xgboost import XGBRegressor as M

                return M(
                    n_estimators=n,
                    learning_rate=0.05,
                    max_depth=5,
                    min_child_weight=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    n_jobs=1,
                    random_state=seed,
                    **dict(early_stopping_rounds=100) if es else {}
                )
            from catboost import CatBoostRegressor as M

            return M(
                iterations=n,
                learning_rate=0.05,
                random_seed=seed,
                thread_count=1,
                verbose=0,
                allow_writing_files=False,
            )

        m = mk(2000, True)
        if lib == "lightgbm":
            import lightgbm

            m.fit(
                a[t], y[t], eval_set=[(a[v], y[v])], callbacks=[lightgbm.early_stopping(100, verbose=False)]
            )
            n = m.best_iteration_
        elif lib == "xgboost":
            m.fit(a[t], y[t], eval_set=[(a[v], y[v])], verbose=False)
            n = m.best_iteration + 1
        else:
            m.fit(a[t], y[t], eval_set=(a[v], y[v]), early_stopping_rounds=100)
            n = m.tree_count_
        s = crps_scale(y[v], m.predict(a[v]), np.ones(len(v)))
        return mk(max(20, int(n)), False).fit(a, y).predict(b), np.full(len(b), s)

    return f


def forest(a, y, b, seed):
    """random forest with quantile leaves"""
    from quantile_forest import RandomForestQuantileRegressor as Q

    Z = np.linspace(0.025, 0.975, 20)
    m = Q(n_estimators=300, max_features=0.5, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(a, y)
    o = m.predict(a, quantiles=list(Z), oob_score=True)
    mo = m.predict(a, quantiles="mean", oob_score=True)
    so = np.maximum(o.std(1), 0.001)
    k = crps_scale(y, mo, so)
    return m.predict(b, quantiles="mean"), k * np.maximum(m.predict(b, quantiles=list(Z)).std(1), 0.001)


def gp(a, y, b, seed):
    """Gaussian process with a squared exponential kernel"""
    from sklearn.gaussian_process import GaussianProcessRegressor as G
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel as W, ConstantKernel as C

    z = normal_scores(a)
    d = a.shape[1]
    r = np.random.RandomState(seed)
    q = r.permutation(len(a))[:600]
    g = G(
        C(1.0) * RBF(np.full(d, np.sqrt(d) * 1.5) if d <= 12 else np.sqrt(d) * 1.5, (0.1, 1000.0))
        + W(0.1, (1e-4, 2)),
        normalize_y=True,
        random_state=seed,
    ).fit(z(a[q]), y[q])
    t, v = validation_split(len(y), seed)
    mu, sd = (
        G(g.kernel_, optimizer=None, normalize_y=True).fit(z(a[t]), y[t]).predict(z(a[v]), return_std=True)
    )
    k = crps_scale(y[v], mu, sd)
    mu, sd = G(g.kernel_, optimizer=None, normalize_y=True).fit(z(a), y).predict(z(b), return_std=True)
    return mu, k * sd


ALL = {
    "Ridge": constant_variance(ridge),
    "Decision tree": constant_variance(tree),
    "FIGS": constant_variance(figs),
    "HSTree": constant_variance(hstree),
    "RuleFit": constant_variance(rulefit),
    "Spline GAM": constant_variance(lambda s: SplineGAM()),
    "NAM": neural("nam", 2),
    "NAE": nae,
    "NAMLSS": neural("namlss", 2),
    "EBM, no pairs": ebm_no_pairs,
    "EBM": ebm_with_pairs,
    "EBM-V": None,
    "Random forest": forest,
    "LightGBM": boosted("lightgbm"),
    "XGBoost": boosted("xgboost"),
    "CatBoost": boosted("catboost"),
    "CatBoost-V": with_variance(_catboost_v),
    "NGBoost": with_variance(_ngboost),
    "Deep ensemble": neural("ensemble", 5),
    "Gaussian process": gp,
}
