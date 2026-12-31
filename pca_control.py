"""
CL672 Project: Control Procedures for Residuals Associated with PCA
Implementing Jackson & Mudholkar (1979) - Technometrics, Vol.21, No.3

Author: Pankaj Gurjar (CL672 course project)
Course: Applied Multivariate Statistics in Chemical Engineering

This script fully implements:
1. PCA on covariance matrix (eigendecomposition)
2. Q-statistic (SPE - Squared Prediction Error) computation
3. Jackson-Mudholkar control limits (Gaussian approximation)
4. Hotelling's T² statistic
5. Single observation testing
6. Subgroup analysis (Qo Fisher, QL logit)
7. All visualizations
"""

import sys

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')   # a Windows terminal may not know λ, θ or χ

# ─────────────────────────────────────────────────────────────────
# 1.  ORIGINAL COVARIANCE MATRIX  (Table 1 of the paper, which lists it ×10⁵)
#     9 variables: Shoulder-R/G/B, MiddleTone-R/G/B, Toe-R/G/B
# ─────────────────────────────────────────────────────────────────
Sigma_raw = np.array([
    [177, 179,  95,  96,  53,  32,  -7,  -4,  -3],
    [179, 419, 245, 131, 181, 127,  -2,   1,   4],
    [ 95, 245, 302,  60, 109, 142,   4,   4,  11],
    [ 96, 131,  60, 158, 102,  42,   4,   3,   2],
    [ 53, 181, 109, 102, 137,  96,   4,   5,   6],
    [ 32, 127, 142,  42,  96, 128,   2,   2,   8],
    [ -7,  -2,   4,   4,   4,   2,  34,  31,  33],
    [ -4,   1,   4,   3,   5,   2,  31,  39,  39],
    [ -3,   4,  11,   2,   6,   8,  33,  39,  48],
], dtype=float) * 1e-5
assert np.array_equal(Sigma_raw, Sigma_raw.T), "a covariance matrix must be symmetric"

var_names = [
    'Shoulder-R', 'Shoulder-G', 'Shoulder-B',
    'MidTone-R',  'MidTone-G',  'MidTone-B',
    'Toe-R',      'Toe-G',      'Toe-B'
]

p = 9   # number of variables
k = 5   # number of principal components to retain (as in paper)

# ─────────────────────────────────────────────────────────────────
# 2.  EIGENDECOMPOSITION
# ─────────────────────────────────────────────────────────────────
eigenvalues, eigenvectors = np.linalg.eigh(Sigma_raw)
# Sort descending
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]   # columns = eigenvectors (U-vectors)

Lambda = np.diag(eigenvalues)         # Λ  diagonal matrix of eigenvalues
U = eigenvectors                       # U  orthogonal matrix of eigenvectors

# Sub-matrices for first k components
Uk = U[:, :k]                          # p×k
Lk = np.diag(eigenvalues[:k])         # k×k

print("=" * 60)
print("EIGENVALUES (characteristic roots):")
for i, lam in enumerate(eigenvalues):
    print(f"  λ{i+1} = {lam:.6f}  (×10⁻⁵: {lam*1e5:.4f})")

var_explained = eigenvalues / eigenvalues.sum() * 100
cum_var = np.cumsum(var_explained)
print(f"\nVariance explained by first {k} PCs: {cum_var[k-1]:.2f}%")

# ─────────────────────────────────────────────────────────────────
# 3.  THETA PARAMETERS  (for Q control limit)
#     θᵢ = Σⱼ₌ₖ₊₁ᵖ λⱼⁱ   for i=1,2,3
# ─────────────────────────────────────────────────────────────────
residual_eigs = eigenvalues[k:]   # last (p-k) eigenvalues

theta1 = np.sum(residual_eigs)
theta2 = np.sum(residual_eigs**2)
theta3 = np.sum(residual_eigs**3)
h0     = 1 - (2 * theta1 * theta3) / (3 * theta2**2)

print(f"\nTheta parameters (from remaining {p-k} eigenvalues):")
print(f"  θ₁ = {theta1:.8f}")
print(f"  θ₂ = {theta2:.8f}")
print(f"  θ₃ = {theta3:.8f}")
print(f"  h₀ = {h0:.4f}  (paper reports h₀ = 0.152)")

# ─────────────────────────────────────────────────────────────────
# 4.  CONTROL LIMIT FOR Q  (Eq. 3.4 in paper)
#
#  Qα = θ₁ [  c_α √(2θ₂h₀²)/θ₁  +  1  + θ₂h₀(h₀-1)/θ₁²  ]^(1/h₀)
# ─────────────────────────────────────────────────────────────────
def Q_control_limit(alpha=0.05):
    ca = stats.norm.ppf(1 - alpha)
    term1 = ca * h0 * np.sqrt(2 * theta2) / theta1    # h0, not √(h0²): the sign matters when h0 < 0
    term2 = 1
    term3 = theta2 * h0 * (h0 - 1) / theta1**2
    Qa = theta1 * (term1 + term2 + term3) ** (1 / h0)
    return Qa

Q_limit_95 = Q_control_limit(0.05)
Q_limit_99 = Q_control_limit(0.01)
print(f"\nQ control limits:")
print(f"  Q_95 = {Q_limit_95:.6f}")
print(f"  Q_99 = {Q_limit_99:.6f}")
print(f"  Paper reports Q_95 ≈ 0.0017")

# ─────────────────────────────────────────────────────────────────
# 5.  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────
def check_finite(x):
    """A missing value would give Q = nan, and nan > limit is False: the observation would pass as in control."""
    if not np.isfinite(x).all():
        raise ValueError("the observation has a missing or infinite value")

def compute_principal_components(x):
    """Compute W-normalised PCs: y = Λ^(-1/2) U' x  → unit variance"""
    check_finite(x)
    Lk_sqrt_inv = np.diag(1.0 / np.sqrt(eigenvalues[:k]))
    y = Lk_sqrt_inv @ Uk.T @ x
    return y

def compute_T2(x):
    """Hotelling T² = y'y (sum of squared standardised PCs)"""
    y = compute_principal_components(x)
    return float(y @ y)

def compute_Q(x):
    """Q = (x - x̂)'(x - x̂)  residual sum of squares"""
    check_finite(x)
    x_hat = Uk @ Uk.T @ x   # projection onto PC subspace
    residual = x - x_hat
    return float(residual @ residual)

def c_statistic(Q_val):
    """Normalised statistic c ~ N(0,1) under H₀ (Eq. 3.3)"""
    inner = (Q_val / theta1) ** h0 - 1 - theta2 * h0 * (h0 - 1) / theta1**2
    c = theta1 * inner / (h0 * np.sqrt(2 * theta2))   # h0, not √(h0²): the sign matters when h0 < 0
    return float(c)

def Q_p_value(Q_val):
    """One-sided p-value for Q"""
    c = c_statistic(Q_val)
    return 1 - stats.norm.cdf(c)

# ─────────────────────────────────────────────────────────────────
# 6.  REPRODUCE TABLE 3 FROM PAPER
#     Three observations (deviations from standard)
# ─────────────────────────────────────────────────────────────────
obs_data = {
    'Obs.1 (Normal)': np.array([ .01,  .02,  .01, -.01,  .00,  .01,  .04,  .02,  .02]),
    'Obs.2 (Sign flip)': np.array([ .01,  .02,  .01, -.01,  .00,  .01,  .04,  .02, -.02]),
    'Obs.3 (Transposition)': np.array([ .01,  .02,  .01, -.01,  .00,  .01,  .04,  .02,  .20]),
}

print("\n" + "=" * 60)
print("TABLE 3 REPRODUCTION  (Paper's numerical example)")
print("=" * 60)
print(f"{'Statistic':<18} {'Obs.1':>12} {'Obs.2':>14} {'Obs.3':>14}  Limit")
print("-" * 62)

T2_vals, Q_vals, p_vals = [], [], []
for name, x in obs_data.items():
    T2 = compute_T2(x)
    Q  = compute_Q(x)
    pv = Q_p_value(Q)
    T2_vals.append(T2); Q_vals.append(Q); p_vals.append(pv)

T2_limit = stats.chi2.ppf(0.95, df=k)
print(f"{'T²':<18} {T2_vals[0]:>12.4f} {T2_vals[1]:>14.4f} {T2_vals[2]:>14.4f}  {T2_limit:.2f}")
print(f"{'Q':<18} {Q_vals[0]:>12.6f} {Q_vals[1]:>14.6f} {Q_vals[2]:>14.6f}  {Q_limit_95:.6f}")
print(f"{'p-value (Q)':<18} {p_vals[0]:>12.4f} {p_vals[1]:>14.4f} {p_vals[2]:>14.4f}")
print(f"\nPaper values: T²: 2.12, 0.60, 23.60 | Q: .00056, .00218, .01696")

# ─────────────────────────────────────────────────────────────────
# 7.  GENERATE SYNTHETIC PROCESS DATA FOR EXTENDED ANALYSIS
#     Simulate 100 in-control + 20 out-of-control observations
# ─────────────────────────────────────────────────────────────────
np.random.seed(42)
n_normal = 100
n_fault  = 20

# In-control: MVN with mean=0, covariance=Sigma
normal_data = np.random.multivariate_normal(np.zeros(p), Sigma_raw, n_normal)

# Fault 1: Mean shift (process level change)
mean_shift = np.zeros(p)
mean_shift[6:] = 0.05   # Toe variables shift
fault_mean = np.random.multivariate_normal(mean_shift, Sigma_raw, n_fault // 2)

# Fault 2: Sign error (clerical error type — as in paper)
fault_sign = np.random.multivariate_normal(np.zeros(p), Sigma_raw, n_fault // 2)
fault_sign[:, 8] = -fault_sign[:, 8]   # flip Blue-Toe sign

fault_data = np.vstack([fault_mean, fault_sign])

all_data   = np.vstack([normal_data, fault_data])
labels     = ['Normal'] * n_normal + ['Fault-Mean'] * (n_fault // 2) + ['Fault-Sign'] * (n_fault // 2)

# Compute T² and Q for all observations
T2_all = np.array([compute_T2(x) for x in all_data])
Q_all  = np.array([compute_Q(x)  for x in all_data])
p_all  = np.array([Q_p_value(q)  for q in Q_all])

print(f"\n{'='*60}")
print(f"SYNTHETIC DATA ANALYSIS")
print(f"  Normal obs: {n_normal}  |  Fault obs: {n_fault}")
print(f"  Q violations (normal): {np.sum(Q_all[:n_normal] > Q_limit_95)}")
print(f"  Q violations (fault):  {np.sum(Q_all[n_normal:] > Q_limit_95)}")
print(f"  T² violations (normal): {np.sum(T2_all[:n_normal] > T2_limit)}")
print(f"  T² violations (fault):  {np.sum(T2_all[n_normal:] > T2_limit)}")

# ─────────────────────────────────────────────────────────────────
# 8.  SUBGROUP ANALYSIS
# ─────────────────────────────────────────────────────────────────
def subgroup_stats(observations):
    """
    Compute subgroup statistics for a group of n observations.
    Returns: xbar, T2_O, T2_M, T2_D, QM, QO, QL
    """
    n = len(observations)
    xbar = observations.mean(axis=0)

    # Individual T² and Q
    T2_ind = np.array([compute_T2(x) for x in observations])
    Q_ind  = np.array([compute_Q(x)  for x in observations])
    pi_ind = np.array([Q_p_value(q)  for q in Q_ind])

    # Χ²₀ = sum of individual T²
    chi2_O = T2_ind.sum()

    # Χ²M = n * ȳ'ȳ  (distance of mean from standard)
    ybar = compute_principal_components(xbar)
    chi2_M = n * float(ybar @ ybar)

    # Χ²D = Χ²O - Χ²M  (within-subgroup variability)
    chi2_D = chi2_O - chi2_M

    # QM
    QM = n * compute_Q(xbar)

    # QO (Fisher combination of p-values)
    pi_safe = np.clip(pi_ind, 1e-10, 1 - 1e-10)
    QO = -2 * np.sum(np.log(pi_safe))

    # QL (Logit statistic)
    coef = (1 / np.pi) * np.sqrt(3 * (5 * n + 4) / (n * (5 * n + 2)))
    QL = coef * np.sum(np.log((1 - pi_safe) / pi_safe))

    return {
        'n': n, 'xbar': xbar, 'T2_ind': T2_ind, 'Q_ind': Q_ind, 'pi_ind': pi_ind,
        'chi2_O': chi2_O, 'chi2_M': chi2_M, 'chi2_D': chi2_D,
        'QM': QM, 'QO': QO, 'QL': QL
    }

# Subgroup critical values (n=3)
n_sub = 3
chi2_O_lim = stats.chi2.ppf(0.95, df=n_sub * k)
chi2_M_lim = stats.chi2.ppf(0.95, df=k)
chi2_D_lim = stats.chi2.ppf(0.95, df=(n_sub - 1) * k)
QO_lim     = stats.chi2.ppf(0.95, df=2 * n_sub)
QL_lim     = stats.t.ppf(0.95, df=5 * n_sub + 4)   # one-sided, as in Table 5: only small p-values (large QL) are a signal

print(f"\n{'='*60}")
print(f"SUBGROUP LIMITS (n={n_sub}, α=0.05):")
print(f"  Χ²O: {chi2_O_lim:.2f}  Χ²M: {chi2_M_lim:.2f}  Χ²D: {chi2_D_lim:.2f}")
print(f"  QO:  {QO_lim:.2f}   QL: {QL_lim:.3f}   QM: {Q_limit_95:.6f} (same limit as Q)")

# Create subgroups from synthetic data
subgroup_results = []
for i in range(0, n_normal, n_sub):
    sg = normal_data[i:i+n_sub]
    if len(sg) == n_sub:
        subgroup_results.append(('Normal', subgroup_stats(sg)))

# Fault subgroups
for i in range(0, len(fault_data), n_sub):
    sg = fault_data[i:i+n_sub]
    if len(sg) == n_sub:
        kinds = set(labels[n_normal + i:n_normal + i + n_sub])
        subgroup_results.append((kinds.pop() if len(kinds) == 1 else 'Fault-Mixed', subgroup_stats(sg)))

def subgroup_signals(r):
    """The tests that are significant at the 5% level for one subgroup."""
    checks = {'QO': r['QO'] > QO_lim, 'QL': r['QL'] > QL_lim, 'Χ²D': r['chi2_D'] > chi2_D_lim,
              'QM': r['QM'] > Q_limit_95, 'Χ²M': r['chi2_M'] > chi2_M_lim}
    return [name for name, significant in checks.items() if significant]

print(f"\nSubgroup detection summary:")
print(f"  {'Group':<12} {'subgroups':>9} {'flagged':>8}   number significant at the 5% level, by test")
for group in dict.fromkeys(g for g, _ in subgroup_results):
    signals = [subgroup_signals(r) for g, r in subgroup_results if g == group]
    counts = {t: sum(t in s for s in signals) for t in ('QO', 'QL', 'Χ²D', 'QM', 'Χ²M')}
    print(f"  {group:<12} {len(signals):>9} {sum(map(bool, signals)):>8}   " + "  ".join(f"{t} {c}" for t, c in counts.items()))

# ─────────────────────────────────────────────────────────────────
# 9.  CONTRIBUTION ANALYSIS (candidate variables behind a Q signal; the largest bar can be the wrong one,
#     see contribution_accuracy in detection_rates.py)
# ─────────────────────────────────────────────────────────────────
def variable_contributions(x):
    """Compute contribution of each variable to Q"""
    x_hat = Uk @ Uk.T @ x
    residuals = x - x_hat
    # Signed contributions squared
    contributions = residuals ** 2
    return residuals, contributions

# ─────────────────────────────────────────────────────────────────
# 10. SAVE RESULTS FOR PLOTTING
# ─────────────────────────────────────────────────────────────────
results = {
    'eigenvalues': eigenvalues,
    'var_explained': var_explained,
    'cum_var': cum_var,
    'T2_all': T2_all,
    'Q_all': Q_all,
    'p_all': p_all,
    'labels': labels,
    'n_normal': n_normal,
    'n_fault': n_fault,
    'Q_limit_95': Q_limit_95,
    'Q_limit_99': Q_limit_99,
    'T2_limit': T2_limit,
    'obs_data': obs_data,
    'T2_vals': T2_vals,
    'Q_vals': Q_vals,
    'p_vals': p_vals,
    'subgroup_results': subgroup_results,
    'QO_lim': QO_lim,
    'QL_lim': QL_lim,
    'chi2_M_lim': chi2_M_lim,
    'chi2_D_lim': chi2_D_lim,
    'var_names': var_names,
    'theta1': theta1, 'theta2': theta2, 'h0': h0,
    'Sigma_raw': Sigma_raw,
    'Uk': Uk, 'eigenvalues_k': eigenvalues[:k],
}

import pickle
import os
os.makedirs('results', exist_ok=True)
with open('results/results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("\n[INFO] Results saved. Run generate_plots.py next.")
