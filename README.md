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
- Contribution plots that suggest candidate variables behind a Q signal (the largest bar can be the wrong one, see below)
- A simulated process with injected faults, and the long-run rate at which each chart detects them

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

**False alarms.** For this matrix, with the covariance taken as known, the approximate Q limits are slightly too high: the exact
false-alarm rates are 4.65% at the 95% limit and 0.68% at the 99% limit. Two charts used together give more false alarms than
one: at the 95% limits, 9.4% of normal observations are outside at least one of them. A level of 2.53% per chart (1 − √0.95)
brings this back to 4.7%. The four subgroup tests of the paper's sequence, each at 5%, flag 16% of normal subgroups.

**Detections in the simulated process** at the 95% limits. `pca_control.py` makes one small draw; `detection_rates.py` gives the
long-run rates (400,000 observations per case):

| Observations | Q, one draw | Q, long run | T², one draw | T², long run |
|---|---:|---:|---:|---:|
| Normal (false alarms) | 4 of 100 | 4.7% | 4 of 100 | 5.0% |
| Mean shift in the three toe variables | 1 of 10 | 6.0% | 6 of 10 | 48.8% |
| Sign of Toe-Blue flipped | 3 of 10 | 31.7% | 0 of 10 | 2.7% |

So each chart misses the other's fault: Q sees this mean shift hardly more often than a false alarm. The data come from the same
covariance matrix that sets the limits, so this checks the method on its own model, not on a real process.

**The largest contribution is not always the faulty variable.** A residual is A·x with A = I − UₖUₖ′, so a fault in one variable
spreads to the others. With a fault of 5 standard deviations in Shoulder-G, Shoulder-B or MidTone-R, the largest bar was never
the faulty variable: only 10%, 17% and 26% of such a fault stays in its own residual, and a MidTone variable gets the largest bar.
For Shoulder-R it was right in 94% of the cases, and for the other five variables in almost all.

## Correction

Earlier versions used a wrong covariance matrix: nine entries, mostly in the toe columns, differed from the paper's Table 1, and
the scale was 10⁻⁶ instead of 10⁻⁵. The report as submitted for the course was based on that matrix. The report in `report/`
has since been corrected.

## Run

```
pip install -r requirements.txt
python pca_control.py      # computes everything and saves results/results.pkl
python generate_plots.py   # writes the 7 figures to results/
python detection_rates.py  # long-run alarm rates, writes results/detection_rates.json
```

## Files

```
pca_control.py      the method and all calculations
generate_plots.py   figures
detection_rates.py  long-run false-alarm and detection rates, and how often the largest contribution is right
results/            the 7 figures (scree plot, control charts, paper example, T² vs Q, contributions, ...) and the rates
report/             the project report (corrected after submission)
tests/              the paper's example, the control limits by simulation, and the published rates
```
