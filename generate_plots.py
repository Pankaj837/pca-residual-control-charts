"""
Generate all plots for the CL672 project report.
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats

with open('results/results.pkl', 'rb') as f:
    r = pickle.load(f)

# Colour palette
COL = {'normal': '#2E86AB', 'fault_m': '#E84855', 'fault_s': '#F4A261',
       'limit': '#E84855', 'warning': '#F4A261', 'grid': '#E8EEF4'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'figure.facecolor': 'white', 'axes.facecolor': '#F9FBFD',
                     'axes.grid': True, 'grid.alpha': 0.4, 'grid.color': COL['grid']})

# ─── FIG 1: Scree plot + Cumulative variance ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Figure 1: Eigenvalue Analysis of the Covariance Matrix", fontsize=13, fontweight='bold', y=1.02)

ax = axes[0]
lams = r['eigenvalues'] * 1e5
ax.bar(range(1, len(lams)+1), lams, color=COL['normal'], alpha=0.8, edgecolor='white')
ax.set_xlabel('Principal Component'); ax.set_ylabel('Eigenvalue (×10⁻⁵)')
ax.set_title('Scree Plot'); ax.set_xticks(range(1, len(lams)+1))
for i, v in enumerate(lams):
    ax.text(i+1, v+2, f'{v:.1f}', ha='center', fontsize=8)

ax = axes[1]
ax.plot(range(1, len(lams)+1), r['cum_var'], 'o-', color=COL['normal'], lw=2.5, ms=7)
ax.axhline(95, color=COL['limit'], ls='--', lw=1.5, label='95% threshold')
ax.fill_between(range(1, len(lams)+1), r['cum_var'], alpha=0.15, color=COL['normal'])
ax.set_xlabel('Number of PCs'); ax.set_ylabel('Cumulative Variance Explained (%)')
ax.set_title('Cumulative Explained Variance'); ax.set_xticks(range(1, len(lams)+1))
ax.set_ylim(0, 102); ax.legend()
for i, v in enumerate(r['cum_var']):
    ax.text(i+1, v+1.2, f'{v:.1f}%', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig('results/fig1_scree.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 1 saved.")

# ─── FIG 2: Q control chart (full data) ──────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
fig.suptitle("Figure 2: Q-Statistic (SPE) and T² Control Charts\n(100 Normal + 20 Fault Observations)", fontsize=13, fontweight='bold')

n = r['n_normal'] + r['n_fault']
idx = np.arange(1, n+1)
colors = [COL['normal'] if l == 'Normal' else COL['fault_m'] if l == 'Fault-Mean' else COL['fault_s']
          for l in r['labels']]

ax = axes[0]
ax.axvspan(r['n_normal']+0.5, n+0.5, alpha=0.07, color='red', label='Fault region')
ax.axhline(r['Q_limit_95'], color=COL['limit'], ls='--', lw=2, label=f'UCL₉₅ = {r["Q_limit_95"]:.5f}')
ax.axhline(r['Q_limit_99'], color='darkred', ls=':', lw=1.5, label=f'UCL₉₉ = {r["Q_limit_99"]:.5f}')
ax.scatter(idx, r['Q_all'], c=colors, s=40, zorder=5, edgecolors='white', lw=0.5)
ax.plot(idx, r['Q_all'], color='gray', alpha=0.3, lw=0.8)
ax.set_ylabel('Q Statistic'); ax.set_title('Q-Statistic (Squared Prediction Error)')
ax.legend(loc='upper left', fontsize=9)

# Mark alarms
alarm_idx = np.where(r['Q_all'] > r['Q_limit_95'])[0]
ax.scatter(alarm_idx+1, r['Q_all'][alarm_idx], s=120, marker='x', color='red', lw=2, zorder=6, label='Alarm')

ax = axes[1]
ax.axvspan(r['n_normal']+0.5, n+0.5, alpha=0.07, color='red')
ax.axhline(r['T2_limit'], color=COL['limit'], ls='--', lw=2, label=f'UCL₉₅ = {r["T2_limit"]:.2f}')
ax.scatter(idx, r['T2_all'], c=colors, s=40, zorder=5, edgecolors='white', lw=0.5)
ax.plot(idx, r['T2_all'], color='gray', alpha=0.3, lw=0.8)
ax.set_ylabel('T² Statistic'); ax.set_xlabel('Observation Index')
ax.set_title("Hotelling's T² Control Chart")
ax.legend(loc='upper left', fontsize=9)
alarm_idx2 = np.where(r['T2_all'] > r['T2_limit'])[0]
ax.scatter(alarm_idx2+1, r['T2_all'][alarm_idx2], s=120, marker='x', color='red', lw=2, zorder=6)

# Legend patches
patches = [mpatches.Patch(color=COL['normal'], label='Normal'),
           mpatches.Patch(color=COL['fault_m'], label='Fault: Mean Shift'),
           mpatches.Patch(color=COL['fault_s'], label='Fault: Sign Error')]
fig.legend(handles=patches, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=10)

plt.tight_layout()
plt.savefig('results/fig2_control_charts.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 2 saved.")

# ─── FIG 3: Paper's Table 3 — Q comparison ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("Figure 3: Reproduction of Paper's Numerical Example (Table 3)\nThree Test Observations", fontsize=13, fontweight='bold')

obs_names = ['Obs.1\n(Normal)', 'Obs.2\n(Sign Flip)', 'Obs.3\n(Transposition)']
bar_colors = [COL['normal'], COL['fault_s'], COL['fault_m']]

ax = axes[0]
bars = ax.bar(obs_names, r['Q_vals'], color=bar_colors, alpha=0.85, edgecolor='white', width=0.5)
ax.axhline(r['Q_limit_95'], color=COL['limit'], ls='--', lw=2, label=f'UCL₉₅ = {r["Q_limit_95"]:.5f}')
for bar, val in zip(bars, r['Q_vals']):
    ax.text(bar.get_x()+bar.get_width()/2, val*1.04, f'{val:.5f}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('Q Value'); ax.set_title('Q-Statistic per Observation')
ax.legend(); ax.set_ylim(0, max(r['Q_vals'])*1.2)

ax = axes[1]
bars2 = ax.bar(obs_names, r['T2_vals'], color=bar_colors, alpha=0.85, edgecolor='white', width=0.5)
ax.axhline(r['T2_limit'], color=COL['limit'], ls='--', lw=2, label=f'UCL₉₅ (χ²₅) = {r["T2_limit"]:.2f}')
for bar, val in zip(bars2, r['T2_vals']):
    ax.text(bar.get_x()+bar.get_width()/2, val*1.02, f'{val:.2f}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('T² Value'); ax.set_title("Hotelling's T² per Observation")
ax.legend(); ax.set_ylim(0, max(r['T2_vals'])*1.2)

plt.tight_layout()
plt.savefig('results/fig3_paper_example.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 3 saved.")

# ─── FIG 4: Q vs T² scatter — detection comparison ───────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
fig.suptitle("Figure 4: T² vs Q Scatter Plot — Fault Detection Map", fontsize=13, fontweight='bold')

for label, col in [('Normal', COL['normal']), ('Fault-Mean', COL['fault_m']), ('Fault-Sign', COL['fault_s'])]:
    mask = np.array(r['labels']) == label
    ax.scatter(r['T2_all'][mask], r['Q_all'][mask], c=col, s=60, label=label,
               edgecolors='white', lw=0.7, alpha=0.85)

ax.axvline(r['T2_limit'], color=COL['limit'], ls='--', lw=1.5, label=f'T² UCL = {r["T2_limit"]:.1f}')
ax.axhline(r['Q_limit_95'], color='darkred', ls='--', lw=1.5, label=f'Q UCL = {r["Q_limit_95"]:.5f}')

# Quadrant labels
ax.text(r['T2_limit']*0.3, r['Q_limit_95']*0.3, 'In Control\n(Q✓, T²✓)', ha='center',
        fontsize=9, alpha=0.6, color='green')
ax.text(r['T2_limit']*1.8, r['Q_limit_95']*0.3, 'T² fault\n(Q✓, T²✗)', ha='center',
        fontsize=9, alpha=0.6, color='red')
ax.text(r['T2_limit']*0.3, r['Q_limit_95']*1.35, 'Model mismatch\n(Q✗, T²✓)', ha='center',
        fontsize=9, alpha=0.6, color='darkorange')
ax.text(r['T2_limit']*1.8, r['Q_limit_95']*1.35, 'Both faults\n(Q✗, T²✗)', ha='center',
        fontsize=9, alpha=0.6, color='darkred')

ax.set_xlabel("T² (Hotelling's)"); ax.set_ylabel('Q (SPE)'); ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig('results/fig4_t2_vs_q.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 4 saved.")

# ─── FIG 5: Residual contribution bar chart ──────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Figure 5: Variable Contribution to Q-Statistic\n(Paper's Three Test Observations)", fontsize=13, fontweight='bold')

obs_list = list(r['obs_data'].items())
vnames_short = ['S-R','S-G','S-B','MT-R','MT-G','MT-B','T-R','T-G','T-B']

for ax, (name, x), col in zip(axes, obs_list, bar_colors):
    Uk = r['Uk']; eigenvalues = r['eigenvalues_k']
    x_hat = Uk @ Uk.T @ x
    residuals = x - x_hat
    contribs = residuals ** 2
    bars = ax.bar(vnames_short, contribs * 1e5, color=col, alpha=0.85, edgecolor='white')
    ax.set_title(name.split(' (')[0])
    ax.set_ylabel('Contribution to Q (×10⁻⁵)'); ax.set_xlabel('Variable')
    ax.tick_params(axis='x', rotation=45)
    # highlight max
    max_idx = np.argmax(contribs)
    bars[max_idx].set_edgecolor('black'); bars[max_idx].set_linewidth(2)

plt.tight_layout()
plt.savefig('results/fig5_contributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 5 saved.")

# ─── FIG 6: Q distribution + control limit derivation ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Figure 6: Q-Statistic Distribution and Control Limit (Jackson-Mudholkar Approximation)", fontsize=13, fontweight='bold')

ax = axes[0]
theta1, theta2, h0 = r['theta1'], r['theta2'], r['h0']
# Show normal approx of c-statistic
c_vals = np.linspace(-3.5, 3.5, 400)
ax.plot(c_vals, stats.norm.pdf(c_vals), color=COL['normal'], lw=2.5, label='N(0,1) approx')
ax.fill_between(c_vals[c_vals > 1.645], stats.norm.pdf(c_vals[c_vals > 1.645]),
                color=COL['limit'], alpha=0.3, label='5% rejection region')
ax.axvline(1.645, color=COL['limit'], ls='--', lw=2, label='c₀.₀₅ = 1.645')
ax.set_xlabel('c statistic  (Eq. 3.3)'); ax.set_ylabel('Density')
ax.set_title('Gaussian Approx. of Q (Eq. 3.3–3.4)'); ax.legend()
ax.text(2.2, 0.25, r'$c \approx N(0,1)$', fontsize=12)

ax = axes[1]
# Q limits for various alpha
alphas = np.linspace(0.001, 0.20, 200)
from scipy.stats import norm
Q_limits = []
for a in alphas:
    ca = norm.ppf(1 - a)
    term1 = ca * np.sqrt(2 * theta2 * h0**2) / (theta1 + 1e-30)
    term2 = 1
    term3 = theta2 * h0 * (h0 - 1) / (theta1**2 + 1e-30)
    Qa = theta1 * (term1 + term2 + term3) ** (1 / (h0 + 1e-10))
    Q_limits.append(Qa)

ax.plot(alphas * 100, np.array(Q_limits) * 1e5, color=COL['normal'], lw=2.5)
ax.axvline(5, color=COL['limit'], ls='--', lw=2, label='α = 5%')
ax.axvline(1, color='darkred', ls=':', lw=2, label='α = 1%')
ax.scatter([5], [r['Q_limit_95']*1e5], color=COL['limit'], s=80, zorder=5)
ax.scatter([1], [r['Q_limit_99']*1e5], color='darkred', s=80, zorder=5)
ax.set_xlabel('Significance Level α (%)'); ax.set_ylabel('Q Control Limit (×10⁻⁵)')
ax.set_title('Q Control Limit vs. Significance Level'); ax.legend()

plt.tight_layout()
plt.savefig('results/fig6_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 6 saved.")

# ─── FIG 7: Covariance matrix heatmap + PC loadings ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle("Figure 7: Covariance Structure and PC Loadings", fontsize=13, fontweight='bold')

ax = axes[0]
import matplotlib.cm as cm
Sigma_disp = r['Sigma_raw'] * 1e5
im = ax.imshow(Sigma_disp, cmap='RdBu_r', vmin=-200, vmax=450)
ax.set_xticks(range(9)); ax.set_yticks(range(9))
ax.set_xticklabels(vnames_short, rotation=45, fontsize=8)
ax.set_yticklabels(vnames_short, fontsize=8)
ax.set_title('Within-Week Covariance Matrix (×10⁻⁵)')
plt.colorbar(im, ax=ax, fraction=0.046)
for i in range(9):
    for j in range(9):
        ax.text(j, i, f'{Sigma_disp[i,j]:.0f}', ha='center', va='center',
                fontsize=6, color='white' if abs(Sigma_disp[i,j]) > 200 else 'black')

ax = axes[1]
loadings = r['Uk'] * np.sqrt(r['eigenvalues_k'])
im2 = ax.imshow(loadings.T, cmap='RdBu_r', aspect='auto', vmin=-abs(loadings).max(), vmax=abs(loadings).max())
ax.set_xticks(range(9)); ax.set_yticks(range(5))
ax.set_xticklabels(vnames_short, rotation=45, fontsize=8)
ax.set_yticklabels([f'PC{i+1}' for i in range(5)], fontsize=9)
ax.set_title('PC Loadings (V = UΛ½, first 5 PCs)')
plt.colorbar(im2, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig('results/fig7_structure.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 7 saved.")

print("\nAll 7 figures generated successfully!")
