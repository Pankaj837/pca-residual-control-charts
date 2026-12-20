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
- Single-observation tests that reproduce the paper's three worked examples
- Subgroup tests that combine p-values (Fisher's method and the logit method)
- Contribution plots that point to the variable behind an out-of-control signal
- A simulated process with injected faults, to compare how often each chart detects them

## Results

**The paper's worked example (Table 3) is reproduced.** A test checks this on every push.

| | Paper | This code |
|---|---|---|
| T² of the three observations | 2.12, 0.60, 23.60 | 2.11, 0.60, 23.59 |
| Q of the three observations | 0.00056, 0.00218, 0.01696 | 0.00057, 0.00218, 0.01696 |
| 95% limit for Q | 0.0017 | 0.0017 |
| h₀ | 0.152 | 0.152 |

The second observation has a sign error in one variable. Q flags it and T² does not, which is the paper's main point.

**The paper's subgroup examples (Table 5)** give the same χ² statistics, Q₀ and Qₗ within 1.5%, and the same significant results.
Q_M differs: for set 2 the code gives 0.0078, which agrees with the residuals in the paper's Table 6, while Table 5 prints 0.00684.

**False alarms.** For this matrix the approximate Q limits are slightly strict: the exact false-alarm rates are 4.65% at the 95%
limit and 0.68% at the 99% limit.

**Detections in the simulated process** at the 95% limits (one random draw):

| Observations | Q chart | T² chart |
|---|---:|---:|
| 100 normal (false alarms) | 4 | 4 |
| 10 with a mean shift in the three toe variables | 1 | 6 |
| 10 with the sign of one variable flipped | 3 | 0 |

## Correction

Earlier versions used a wrong covariance matrix: nine entries, mostly in the toe columns, differed from the paper's Table 1, and
the scale was 10⁻⁶ instead of 10⁻⁵. The report as submitted for the course was based on that matrix. The report in `report/`
has since been corrected.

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
report/             the project report (corrected after submission)
tests/              the paper's example, and the control limits by simulation
```
