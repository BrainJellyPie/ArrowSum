"""Public data sets: tuning data sets, TabBench and CTR23.

The files are downloaded into the folder data.
usage: python data_sets.py    writes the table datasets.csv
"""

import json, os, urllib.request
import numpy as np, pandas as pd

ROOT = os.environ.get("ARROWSUM_DATA", os.path.join("..", "data"))
TUNING_PMLB = [
    "225_puma8NH",
    "344_mv",
    "564_fried",
    "503_wind",
    "547_no2",
    "522_pm10",
    "666_rmftsa_ladata",
    "529_pollen",
    "215_2dplanes",
    "560_bodyfat",
    "1027_ESL",
    "1029_LEV",
    "1030_ERA",
]
TUNING_OPENML = {
    "tecator": 505,
    "colleges": 42727,
    "house_prices": 42563,
    "black_friday": 41540,
    "online_news": 42724,
    "yolanda": 42705,
    "buzz": 4549,
    "sensory": 546,
    "quake": 550,
    "sat11": 41980,
}
TABBENCH = [
    "cpu_act",
    "pol",
    "elevators",
    "wine_quality",
    "Ailerons",
    "houses",
    "house_16H",
    "diamonds",
    "Brazilian_houses",
    "Bike_Sharing_Demand",
    "nyc-taxi-green-dec-2016",
    "house_sales",
    "sulfur",
    "medical_charges",
    "MiamiHousing2016",
    "superconduct",
    "yprop_4_1",
    "abalone",
]
CTR23_IDS = {
    "airfoil_self_noise": 44957,
    "auction_verification": 44958,
    "concrete_compressive_strength": 44959,
    "energy_efficiency": 44960,
    "forest_fires": 44962,
    "physiochemical_protein": 44963,
    "geographical_origin_of_music": 44965,
    "solar_flare": 44966,
    "student_performance_por": 44967,
    "naval_propulsion_plant": 44969,
    "QSAR_fish_toxicity": 44970,
    "grid_stability": 44973,
    "video_transcoding": 44974,
    "wave_energy": 44975,
    "sarcos": 44976,
    "kin8nm": 44980,
    "pumadyn32nh": 44981,
    "cps88wages": 44984,
    "socmob": 44987,
    "fps_benchmark": 44992,
    "health_insurance": 44993,
    "cars": 44994,
    "fifa": 45012,
    "space_ga": 45402,
    "Moneyball": 41021,
}
CTR23 = list(CTR23_IDS)
TUNING = TUNING_PMLB + list(TUNING_OPENML)


def fetch(url, rel):
    """local copy of a public file"""
    p = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        open(p, "wb").write(urllib.request.urlopen(url).read())
    return p


def _num(X):
    """numeric variables, with integer codes for the values of categorical variables"""
    o = {}
    for c in X:
        v = X[c]
        if not pd.api.types.is_numeric_dtype(v) or isinstance(v.dtype, pd.CategoricalDtype):
            q = pd.to_numeric(v.astype(str), errors="coerce")
            k = v.isna()
            v = (
                q
                if q[~k].notna().all()
                else pd.Series(pd.factorize(v.astype(str), sort=True)[0], index=v.index)
                .astype(float)
                .where(~k)
            )
        o[c] = v.astype(float)
    return pd.DataFrame(o)


def table(name):
    """variables and outcome of a data set"""
    if name in TUNING_PMLB:
        d = pd.read_csv(
            fetch(
                f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{name}/{name}.tsv.gz",
                f"pmlb/{name}.tsv.gz",
            ),
            sep="\t",
            compression="gzip",
        )
        return _num(d.drop(columns="target")), d.target.values.astype(float)
    if name in TABBENCH:
        d = pd.read_csv(
            fetch(
                f"https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/reg_num/{name}.csv",
                f"tabbench/reg_num_{name}.csv",
            )
        )
        return _num(d.iloc[:, :-1]), d.iloc[:, -1].values.astype(float)
    k = {**CTR23_IDS, **TUNING_OPENML}[name]
    q = json.load(open(fetch(f"https://www.openml.org/api/v1/json/data/{k}", f"openml/{name}.json")))[
        "data_set_description"
    ]
    d = pd.read_parquet(
        fetch(
            f"https://data.openml.org/datasets/{k // 10000:04d}/{k:04d}/dataset_{k}.pq", f"openml/{name}.pq"
        )
    )
    t = q["default_target_attribute"]
    ig = q.get("ignore_attribute") or []
    ig = [ig] if isinstance(ig, str) else ig
    return (
        _num(d.drop(columns=[t] + [c for c in ig + [q.get("row_id_attribute")] if c in d])),
        pd.to_numeric(d[t]).values.astype(float),
    )


def split(name, seed, ntr=1500, nte=2000, names=False):
    """training and test samples of one random split

    The medians, the choice of the logarithm, and the mean and standard deviation of the
    outcome depend only on the training samples.
    """
    from sklearn.model_selection import train_test_split

    D, y = table(name)
    X = D.values
    i = np.random.RandomState(seed).permutation(len(y))[: ntr + nte]
    X, y = X[i], y[i]
    a, b, c, d = train_test_split(X, y, train_size=min(ntr, int(0.7 * len(y))), random_state=seed)
    if np.isnan(a).any() or np.isnan(b).any():
        f = pd.DataFrame(a).median().fillna(0.0).values
        a, b = np.where(np.isnan(a), f, a), np.where(np.isnan(b), f, b)
    lg = c.min() > 0 and pd.Series(c).skew() > 1
    if lg:
        d = np.log(np.where(d > 0, d, c.min()))
        c = np.log(c)
    k = a.std(0) > 0
    m, s = c.mean(), c.std()
    o = (a[:, k], b[:, k], (c - m) / s, (d - m) / s)
    return (
        o + (dict(cols=[q for q, u in zip(D.columns, k) if u], mean=m, sd=s, log=bool(lg)),) if names else o
    )


if __name__ == "__main__":
    from results_io import RESULTS

    R = []
    for n in TABBENCH + CTR23:
        D, y = table(n)
        a, b, c, d, q = split(n, 0, names=True)
        R.append(
            dict(
                name=n,
                source="TabBench" if n in TABBENCH else "CTR23",
                N=len(y),
                d=D.shape[1],
                train=len(a),
                test=len(b),
                used=a.shape[1],
                log=q["log"],
            )
        )
    os.makedirs(RESULTS, exist_ok=True)
    pd.DataFrame(R).to_csv(os.path.join(RESULTS, "datasets.csv"), index=False)
