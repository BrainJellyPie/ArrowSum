# ArrowSum

ArrowSum is an additive model for tables with a numerical outcome. Each term (one variable or one pair of variables) contributes an arrow with a horizontal component `s` (evidence) and a vertical component `a` (push). For the sums `S` and `A` of the two components, the prediction is `A/S` and the predicted variance is `1/S`.

The repository contains the code of the model, the comparison methods and the experiments. Data and results are not included. The data sets are public and are downloaded by the code.

## Installation

Python 3.13 is required.

```bash
pip install -r requirements.txt
```

## Example

All commands are run in the folder `src`.

```bash
cd src
python example.py
```

The example fits ArrowSum to 1,000 simulated samples and prints the arrows of one test sample. The run time is less than one minute.

## Use with other data

```python
from arrowsum import ArrowSum

model = ArrowSum().fit(X_train, y_train)          # numeric arrays without missing values
mean, sd = model.predict_dist(X_test)             # mean and standard deviation of each prediction
evidence, push, start = model.arrows(X_test)      # arrows of every term for every sample
```

`model.B.pairs` lists the selected pairs of variables. The columns of `evidence` and `push` contain first the variables and then the pairs.

## Files

| File | Content |
|---|---|
| `src/arrowsum.py` | ArrowSum, the one-number model and the two-number model |
| `src/step_curves.py` | Step curves |
| `src/smooth_curves.py` | Smooth curves |
| `src/data_sets.py` | Download and preparation of the data sets |
| `src/comparison_methods.py`, `src/further_methods.py` | Comparison methods |
| `src/analyses.py`, `src/scale_criterion.py` | Experiments |
| `src/scores.py`, `src/method_names.py` | Errors of all methods and statistical tests |
| `src/results_io.py` | Folder of the results |

## Experiments

```bash
python analyses.py benchmark             # all methods on 43 data sets
python scores.py                         # errors and statistical tests
python analyses.py simulations           # data from three known models
python analyses.py curve_error           # error of the fitted curves
python analyses.py initial_values        # different initial values
python analyses.py missing_values        # missing values
python analyses.py sites                 # models from several sites
python analyses.py sample_size           # number of training samples
python analyses.py house_prices          # house sales
python analyses.py neighboring_houses    # pairs of neighboring houses
python scale_criterion.py                # criterion for the scale
python further_methods.py tabpfn         # further methods
python further_methods.py catboost_two_stage
python further_methods.py ebm_more_pairs
```

Every command saves its results in the folder `results`. Results that already exist are kept. The environment variables `ARROWSUM_DATA` and `ARROWSUM_RESULTS` select other folders for the data and the results.

## Data

The first use of a data set downloads the files into the folder `data` (about 520 MB for all data sets).

| Collection | Source |
|---|---|
| TabBench | https://huggingface.co/datasets/inria-soda/tabular-benchmark |
| CTR23 and AutoML benchmark | https://www.openml.org |
| Penn Machine Learning Benchmarks | https://github.com/EpistasisLab/pmlb |

## Further files

Two comparison methods need further files.

- The neural additive experts use the software of their authors (https://github.com/Teddy-XiongGZ/NAE) in the folder `ext/NAE`.
- TabPFN uses the package `tabpfn` (version 10.5.0) and the weights of TabPFN v2, with the path in the environment variable `TABPFN_CKPT`.
