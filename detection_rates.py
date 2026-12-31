"""Long-run alarm rates of the charts in pca_control.py, by simulation.

pca_control.py draws only 10 observations per fault, so its counts are very uncertain. This script uses many more draws from
the same model (the paper's covariance matrix, taken as known). It checks the charts on data from their own model; it says
nothing about how they do on a real process.

Run: python detection_rates.py   (writes results/detection_rates.json)
"""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from scipy import stats

with contextlib.redirect_stdout(io.StringIO()):
    import pca_control as pc

N = 400_000          # observations per case; standard error of a rate is at most 0.08 percentage points
SIZE = 5             # size of a single-variable fault, in standard deviations of that variable


def statistics(x):
    scores = x @ pc.Uk
    residual = x - scores @ pc.Uk.T
    return (residual ** 2).sum(axis=1), (scores ** 2 / pc.eigenvalues[: pc.k]).sum(axis=1), residual


def percent(flags):
    return round(100 * float(np.mean(flags)), 2)


def single_observation_rates(rng):
    good = rng.multivariate_normal(np.zeros(pc.p), pc.Sigma_raw, N)
    shifted, flipped = good + pc.mean_shift, good.copy()
    flipped[:, 8] *= -1
    out = {}
    for name, x in (("normal", good), ("toe_mean_shift", shifted), ("toe_blue_sign_flip", flipped)):
        q, t2, _ = statistics(x)
        a, b = q > pc.Q_limit_95, t2 > pc.T2_limit
        out[name] = {"Q": percent(a), "T2": percent(b), "either": percent(a | b)}
    each = 1 - np.sqrt(0.95)                                     # level per chart that gives 5 % for two independent charts
    q, t2, _ = statistics(good)
    adjusted = (q > pc.Q_control_limit(each)) | (t2 > stats.chi2.ppf(1 - each, pc.k))
    out["normal_with_2.53_percent_per_chart"] = {"either": percent(adjusted)}
    return out


def subgroup_rates(rng):
    """The four tests of the paper's sequence on normal subgroups of n = 3, each at 5 %."""
    n = pc.n_sub
    x = rng.multivariate_normal(np.zeros(pc.p), pc.Sigma_raw, (N // 4, n))
    q, t2, _ = statistics(x.reshape(-1, pc.p))
    c = pc.theta1 * ((q / pc.theta1) ** pc.h0 - 1 - pc.theta2 * pc.h0 * (pc.h0 - 1) / pc.theta1 ** 2)
    c /= np.sqrt(2 * pc.theta2) * pc.h0
    q_fisher = -2 * stats.norm.logsf(c).reshape(-1, n).sum(axis=1)
    q_mean, t2_mean, _ = statistics(x.mean(axis=1))
    chi2_m = n * t2_mean
    chi2_d = t2.reshape(-1, n).sum(axis=1) - chi2_m
    flags = {"Q_O": q_fisher > pc.QO_lim, "chi2_D": chi2_d > pc.chi2_D_lim,
             "Q_M": n * q_mean > pc.Q_limit_95, "chi2_M": chi2_m > pc.chi2_M_lim}
    return {**{name: percent(f) for name, f in flags.items()}, "any": percent(np.any(list(flags.values()), axis=0))}


def contribution_accuracy(rng):
    """How often the variable with the fault has the largest contribution, among the observations that Q flags."""
    good = rng.multivariate_normal(np.zeros(pc.p), pc.Sigma_raw, N // 4)
    out = {}
    for j, name in enumerate(pc.var_names):
        x = good.copy()
        x[:, j] += SIZE * np.sqrt(pc.Sigma_raw[j, j])
        q, _, residual = statistics(x)
        flagged = q > pc.Q_limit_95
        largest = (residual[flagged] ** 2).argmax(axis=1)
        out[name] = {"flagged_by_Q": percent(flagged), "largest_bar_is_the_faulty_variable": percent(largest == j),
                     "usual_largest_bar": pc.var_names[int(np.bincount(largest, minlength=pc.p).argmax())],
                     "share_of_the_fault_left_in_its_own_residual": round(1 - float(pc.Uk[j] @ pc.Uk[j]), 3)}
    return out


def main():
    rng = np.random.default_rng(0)
    result = {"single_observation_percent": single_observation_rates(rng), "normal_subgroups_percent": subgroup_rates(rng),
              f"contributions_for_a_fault_of_{SIZE}_sd": contribution_accuracy(rng)}
    path = Path("results/detection_rates.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
