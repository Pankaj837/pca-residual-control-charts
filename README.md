# Control charts for PCA residuals (Jackson & Mudholkar, 1979)

![CI](https://github.com/Pankaj837/pca-residual-control-charts/actions/workflows/ci.yml/badge.svg)

Course project for CL672 (Applied Multivariate Statistics in Chemical Engineering). It implements and extends
J. E. Jackson and G. S. Mudholkar, "Control Procedures for Residuals Associated with Principal Component
Analysis", *Technometrics* 21(3), 341-349 (1979).

When a process is monitored with PCA, Hotelling's T² checks the part of each observation that the kept
components explain. The residual sum of squares Q (squared prediction error) checks the rest. The paper
gives a Gaussian approximation for the distribution of Q, which turns it into a practical control chart.

## What the code does

- PCA on the paper's 9-variable covariance matrix (photographic film data, Table 1)
- Q statistic and its Jackson-Mudholkar control limit, with the standardised c statistic and p-values
- Hotelling's T² for the same observations, and a comparison of the two charts
- Single-observation tests on the paper's three worked examples (the results do not match the paper, see [Known issue](#known-issue))
- Subgroup tests that combine p-values (Fisher's method and the logit method)
- Contribution plots that point to the variable behind an out-of-control signal
- A simulated process with injected faults, to compare how often each chart detects them

## Results

**The control limits are correct for the model in the code.** On 400,000 simulated normal observations the 95% and 99% limits
for Q gave 5.1% and 0.9% false alarms, and the 95% limit for T² gave 5.0%. A test checks this on every push.

Detections in the simulated process at the 95% limits:

| Observations | Q chart | T² chart |
|---|---:|---:|
| 100 normal (false alarms) | 4 | 4 |
| 10 with a mean shift in the three toe variables | 10 | 10 |
| 10 with the sign of one variable flipped | 1 | 0 |

## Known issue

**The paper's worked example is not reproduced.**

| | Paper | This code |
|---|---|---|
| T² of the three observations | 2.12, 0.60, 23.60 | 26.38, 17.94, 90.52 |
| Q of the three observations | 0.00056, 0.00218, 0.01696 | 0.00060, 0.00130, 0.03472 |
| 95% limit for Q | 0.0017 | 0.00023 |
| h₀ | 0.152 | 0.293 |

The method passes the simulation check above, so the likely cause is a copying error in the covariance matrix or in the three
observations. One such error was found: an entry read 2 where its mirror entry read 8. It is now 8, the value the
eigendecomposition already used, so the table above did not change. The rest has to be checked against the printed paper.

The project report in `report/` was written before this was noticed. Its statements that the paper's numbers are reproduced exactly
and that the Q chart detects all sign errors are wrong.

## Run

```
pip install -r requirements.txt
python pca_control.py      # computes everything and saves results/results.pkl
python generate_plots.py   # writes the 7 figures to results/
```

## Files

```
pca_control.py      the method and all calculations
generate_plots.py   figures
results/            the 7 figures (scree plot, control charts, paper example, T² vs Q, contributions, ...)
report/             the project report (see Known issue)
tests/              checks of the control limits by simulation
```
