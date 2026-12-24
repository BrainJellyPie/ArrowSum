"""Scale from the lowest CRPS and from the highest likelihood on the validation samples."""

import os
import numpy as np, pandas as pd
from scipy.stats import norm
from results_io import RESULTS as OUT
from data_sets import split
from arrowsum import ArrowSum, crps_gauss

NAMES = [
    "1029_LEV",
    "503_wind",
    "522_pm10",
    "547_no2",
    "560_bodyfat",
    "666_rmftsa_ladata",
    "black_friday",
    "buzz",
    "colleges",
    "house_prices",
    "quake",
    "sensory",
]
Q = np.linspace(0.05, 0.95, 19)
if __name__ == "__main__":
    R = []
    for n in NAMES:
        for sd in (0, 1):
            Xa, Xb, ya, yb = split(n, sd)
            for criterion in ("likelihood", "crps"):
                for mode in ("arrow", "one_number", "two_numbers"):
                    mu, s = ArrowSum(seed=sd, criterion=criterion, mode=mode).fit(Xa, ya).predict_dist(Xb)
                    z = np.abs(yb - mu) / s
                    cv = np.array([np.mean(z < norm.ppf(0.5 + q / 2)) for q in Q])
                    R.append(
                        dict(
                            data=n,
                            seed=sd,
                            model=mode,
                            criterion=criterion,
                            crps=crps_gauss(yb, mu, s).mean(),
                            cov90=cv[17],
                            gap=np.abs(cv - Q).mean(),
                        )
                    )
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(R).to_csv(os.path.join(OUT, "scale_criterion.csv"), index=False)
