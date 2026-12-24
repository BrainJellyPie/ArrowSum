"""Example: ArrowSum fitted to simulated data with five variables."""

import numpy as np

from analyses import sample, true_model
from arrowsum import ArrowSum, crps_gauss

model = true_model("arrow", seed=0)
X, y, _, _ = sample(model, 1000, seed=0)
X_test, y_test, mean_true, sd_true = sample(model, 5000, seed=1)

fitted = ArrowSum(pairs=False).fit(X, y)
mean, sd = fitted.predict_dist(X_test)
print(f"Distribution error, ArrowSum    {crps_gauss(y_test, mean, sd).mean():.3f}")
print(f"Distribution error, true model  {crps_gauss(y_test, mean_true, sd_true).mean():.3f}")
print(f"Coverage of 90% intervals       {100 * np.mean(np.abs(y_test - mean) < 1.645 * sd):.1f}%")

# Explanation of the first test sample. The prediction is given in standardized units of the outcome.
evidence, push, start = fitted.arrows(X_test[:1])
print("Variable  Evidence    Push")
for j in range(X.shape[1]):
    print(f"x{j + 1}        {evidence[0, j]:8.2f}{push[0, j]:8.2f}")
S = start + evidence.sum()
A = push.sum()
print(f"Sum       {S:8.2f}{A:8.2f}")
print(f"Prediction A/S = {A / S:.2f}, standard deviation 1/sqrt(S) = {S ** -0.5:.2f}")
