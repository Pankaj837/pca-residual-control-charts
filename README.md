# Control charts for PCA residuals (Jackson & Mudholkar, 1979)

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
- Single-observation tests that reproduce the paper's worked examples
- Subgroup tests that combine p-values (Fisher's method and the logit method)
- Contribution plots that point to the variable behind an out-of-control signal
- A simulated process with injected faults, to compare how fast each chart detects them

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
report/             the project report
```
