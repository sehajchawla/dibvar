"""Summary figure: 95% upper limits (Bayesian, flat prior) on the fraction of sightlines whose 862.1 nm DIB changes
linearly by at least a given amount end to end over the DR4 baseline, for the whole band and for the dominant
distance cell. Reads results/checks/incidence_v05.csv (scripts/headline_v05.py); solid: no null-bias subtraction, dashed: additive bias subtracted.
Usage: python3 scripts/fig_incidence.py  -> paper/figures/fig6_incidence.{pdf,png}"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = 'paper/figures/'
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#1f2328', '#59636e', '#e6e8eb'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
inc = pd.read_csv('results/checks/incidence_v05.csv')
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for model, col, lab, dy in [('whole sightline', BLUE, 'whole sightline', (11.5, 1.7)), ('dominant cell', ORANGE, 'dominant distance cell', (27, 40))]:
    g = inc[(inc.model == model) & (inc.bias == 'none')].sort_values('end_to_end')
    x = 100 * g.end_to_end.values; y = 100 * g.p_ul95.values
    ax.plot(x, y, color=col, lw=2, marker='o', ms=4.5, mec='white', mew=1, zorder=3)
    g2 = inc[(inc.model == model) & (inc.bias == 'additive')].sort_values('end_to_end')
    ax.plot(100 * g2.end_to_end.values, 100 * g2.p_ul95.values, color=col, lw=1, ls='--', zorder=2)
    ax.text(*dy, lab, color=INK, fontsize=7, va='center')
ax.axhline(100 * 3 / 249, color=INK2, lw=0.8, ls=':', zorder=1)
ax.text(11, 100 * 3 / 249 * 0.85, 'limit for no detections among 249 stars', color=INK2, fontsize=6.5, va='top')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(8, 125); ax.set_ylim(0.7, 100)
ax.set_xticks([10, 20, 35, 50, 100]); ax.set_xticklabels(['10', '20', '35', '50', '100'])
ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(['1', '3', '10', '30'])
ax.minorticks_off(); ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel('end-to-end change over 5.5 yr [per cent]'); ax.set_ylabel('fraction of sightlines [per cent]')
ax.text(0.97, 0.97, 'excluded above the curves\ndashed: null bias subtracted', transform=ax.transAxes, ha='right', va='top', fontsize=6.5, color=INK2)
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(f'{OUT}fig6_incidence.{ext}', dpi=200)
