"""Paper figures (static, PDF + PNG) from data/work/<prefix> products.
Usage: python3 scripts/make_figures.py data/work/lk3"""
import sys, glob, subprocess, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'src')
from dibvar.io import load_epochs, WAVE
from dibvar.constraint import load, linear_coeffs, loglike
pre = sys.argv[1]; OUT = 'paper/figures/'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 1.2, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
MU1, MU2 = 862.31, 864.62
T0 = 2455197.5
def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(OUT + name + '.png'); plt.close(fig); print('wrote', name)

df, S = load(pre)
red = df[(df.grp == 'reddened') & (df.EW0_mA > 30) & (df.EW2_mA > 30)].copy()
red['snr_dib'] = [r.EW0_mA / np.median(S[(r.source_id, 'reddened')]['A']['e']) for r in red.itertuples()]
red = red.sort_values('snr_dib', ascending=False)

# ---------------- Fig 1: epoch spectra of the best sightline
sid = int(red.source_id.iloc[0])
f = subprocess.run(['grep', '-l', str(sid)] + glob.glob('data/raw/**/chunk_*.csv', recursive=True), capture_output=True, text=True).stdout.split()[0]
eps = load_epochs(f)[sid]
F = np.array([e['flux'] for e in eps]); med = np.nanmedian(F, 0)
fig, ax = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.08))
for fl in F: ax[0].plot(WAVE, fl, color=BLUE, lw=0.4, alpha=0.25)
ax[0].plot(WAVE, med, color=INK, lw=1.0, label=f'median of {len(F)} epochs')
for m, lab in [(MU1, 'DIB 862.1'), (MU2, 'DIB 864.8')]:
    for a in ax: a.axvline(m, color=ORANGE, lw=0.8, ls='--')
    ax[0].text(m + 0.1, 1.035, lab, color=INK2, fontsize=8)
for fl in F: ax[1].plot(WAVE, fl - med, color=BLUE, lw=0.4, alpha=0.25)
ax[0].set_ylabel('normalised flux'); ax[1].set_ylabel('epoch − median'); ax[1].set_xlabel('vacuum wavelength, barycentric [nm]')
ax[0].set_xlim(855, 869); ax[0].set_ylim(0.7, 1.06); ax[1].set_ylim(-0.06, 0.06)
r0 = red.iloc[0]
ax[0].set_title(f'Gaia DR4 {sid}: T_eff = {r0.teff/1e3:.0f} kK, G_RVS = {r0.grvs_mag:.1f}, EW(862.1) = {r0.EW0_mA:.0f} mÅ', fontsize=9, color=INK, loc='left')
ax[0].legend(loc='lower left')
save(fig, 'fig1_epochs')

# ---------------- Fig 2: dEW/EW time series, top sightlines + weighted population mean
from dibvar.likelihood import prepare
def series(sid, grp):
    r = df[(df.source_id == sid) & (df.grp == grp)].iloc[0]
    t, d, sig, _ = prepare(S[(sid, grp)]['A'], r.EW0_mA, r.k)
    return t, (d - np.average(d, weights=sig**-2)) / r.EW0_mA, sig / r.EW0_mA
fig, ax = plt.subplots(5, 1, figsize=(7, 7.2), sharex=True, gridspec_kw=dict(hspace=0.12))
for i in range(4):
    s_ = int(red.source_id.iloc[i]); t, y, e = series(s_, 'reddened')
    ax[i].errorbar(t + T0 - 2400000.5, 100 * y, 100 * e, fmt='o', ms=3, color=BLUE, ecolor=BLUE, elinewidth=0.6, alpha=0.9)
    ax[i].axhline(0, color=INK2, lw=0.6); ax[i].set_ylabel('ΔEW/EW [%]')
    rr = red.iloc[i]
    ax[i].text(0.01, 0.85, f'{s_}  EW = {rr.EW0_mA:.0f} mÅ', transform=ax[i].transAxes, color=INK2, fontsize=8)
def popmean(grp, ids):
    bins = np.arange(1650, 3700, 120); num = np.zeros(len(bins) - 1); den = np.zeros(len(bins) - 1)
    for s_ in ids:
        t, y, e = series(s_, grp); k = np.digitize(t, bins) - 1; ok = (k >= 0) & (k < len(num))
        np.add.at(num, k[ok], y[ok] / e[ok]**2); np.add.at(den, k[ok], 1 / e[ok]**2)
    c = 0.5 * (bins[1:] + bins[:-1]); m = den > 0
    return c[m], num[m] / den[m], 1 / np.sqrt(den[m])
nul_ids = df[df.grp == 'control_staticDIB'].source_id
for grp, ids, col, lab, off in [('reddened', red.source_id, BLUE, 'reddened (all)', -8), ('control_staticDIB', nul_ids, ORANGE, 'static-DIB null', 8)]:
    c, m, e = popmean(grp, ids)
    ax[4].errorbar(c + T0 - 2400000.5 + off, 100 * m, 100 * e, fmt='o', ms=3.5, color=col, elinewidth=0.8, label=lab)
ax[4].axhline(0, color=INK2, lw=0.6); ax[4].set_ylabel('weighted mean [%]'); ax[4].set_xlabel('BJD − 2400000.5  [d]')
ax[4].legend(loc='lower right', ncol=2)
save(fig, 'fig2_timeseries')

# ---------------- Fig 3: null test + injection recovery (linear-trend coefficient)
R = linear_coeffs(df, S, 'reddened'); N = linear_coeffs(df, S, 'control_staticDIB'); I = linear_coeffs(df, S, 'control_trend2pct')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
bins = np.linspace(-6, 6, 49)
for tab, col, lab in [(N, ORANGE, 'static-DIB null'), (R, BLUE, 'reddened'), (I, AQUA, 'null + 2% trend')]:
    ax[0].hist(tab.a / np.sqrt(tab.c), bins, density=True, histtype='step', color=col, lw=1.4, label=lab)
xx = np.linspace(-6, 6, 300); ax[0].plot(xx, np.exp(-xx**2 / 2) / np.sqrt(2 * np.pi), color=INK2, lw=0.8, ls=':', label='N(0,1)')
ax[0].set_xlabel('trend coefficient / its error'); ax[0].set_ylabel('density'); ax[0].legend(fontsize=7)
G = np.linspace(-0.0045, 0.012, 3301)
for tab, col, lab in [(N, ORANGE, 'static-DIB null'), (R, BLUE, 'reddened'), (I, AQUA, 'null + 2% trend')]:
    ll = loglike(tab.a.values, tab.c.values, np.ones(len(tab)), G); ll -= ll.max()
    ax[1].plot(G / 3 * 1e4, ll, color=col, label=lab)
ax[1].axvline(0.02**2 * 1e4, color=AQUA, ls='--', lw=0.8)
ax[1].text(0.02**2 * 1e4 + 0.2, -5.4, 'injected (2%)²', color=INK2, fontsize=8, rotation=90, va='bottom')
ax[1].set_ylim(-6, 0.5); ax[1].set_xlim(-0.5, 7); ax[1].set_xlabel(r'$f_{\rm slow}^2$  [$10^{-4}$]'); ax[1].set_ylabel('Δ ln L')
save(fig, 'fig3_null_injection')

# ---------------- Fig 4: carrier distances from DR4 voxel profiles
cd = pd.read_csv(pre + '_clouddist.csv'); v = pd.read_csv('data/ism_voxels.csv')
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=0.35))
cand = cd[cd.ok & (cd.n_vox >= 12) & (cd.x50.between(0.4, 0.6))].merge(red[['source_id', 'snr_dib']], on='source_id')
ex = cand.sort_values('snr_dib', ascending=False).iloc[0]
hp = int(ex.source_id // 2**35 // 4**6); p = v[(v.healpix == hp) & (v.flags8621 <= 3)].sort_values('dc')
p = p[p.dc <= 1 / ex.parallax * 1.6]
import importlib.util as iu
spec = iu.spec_from_file_location('cdm', 'scripts/cloud_distance.py')
src = open('scripts/cloud_distance.py').read(); pava_src = src[src.index('def pava'):src.index('v = pd.read_csv')]
exec(pava_src)
pin = p[p.dc <= 1 / ex.parallax + 0.05]
iso = pava(pin.ew8621int.values, 1 / np.clip((pin.ew8621int_upper - pin.ew8621int_lower).values / 2, 1e-4, None)**2)
ax[0].errorbar(p.dc, 1e4 * p.ew8621int, [1e4 * (p.ew8621int - p.ew8621int_lower), 1e4 * (p.ew8621int_upper - p.ew8621int)], fmt='o', ms=3, color=BLUE, elinewidth=0.6)
ax[0].step(np.r_[0, pin.dc.values], 1e4 * np.r_[0, iso], where='post', color=INK, lw=1, label='monotone fit')
ax[0].set_ylim(0, 1e4 * p.ew8621int_upper.max() * 1.1)
ax[0].axvline(1 / ex.parallax, color=INK2, lw=0.8, ls=':'); ax[0].axvline(ex.D50_pc / 1e3, color=ORANGE, lw=1)
ax[0].text(1 / ex.parallax, ax[0].get_ylim()[0], ' star', color=INK2, fontsize=7, va='bottom')
ax[0].text(ex.D50_pc / 1e3, ax[0].get_ylim()[1], ' D50', color=INK2, fontsize=7, va='top')
ax[0].set_xlabel('distance [kpc]'); ax[0].set_ylabel('integrated EW(862.1) [mÅ]'); ax[0].set_xlim(0, 1 / ex.parallax * 1.6)
ax[1].hist(cd.x50.dropna(), np.linspace(0, 1.1, 23), color=BLUE, edgecolor='white', lw=1)
ax[1].set_xlabel('D50 / d_star'); ax[1].set_ylabel('sightlines')
ax[2].hist(cd.f_dom.dropna(), np.linspace(0, 1, 21), color=BLUE, edgecolor='white', lw=1)
ax[2].set_xlabel('EW fraction in strongest cell'); ax[2].set_ylabel('sightlines')
save(fig, 'fig4_carrier_distance')

# ---------------- Fig 5: limits vs transverse scale
L = pd.read_csv(pre + '_cloud_limits.csv'); inp = pd.read_csv(pre + '_cloud_inputs.csv')
q = inp.sweep_AU.quantile([0, 1 / 3, 2 / 3, 1]).values
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for kind, col, lab, mk in [('total EW', BLUE, 'whole sightline', 'o'), ('single cloud', ORANGE, 'dominant 0.1–0.5 kpc cell', 's')]:
    rows = [L[L.label == f'{kind}, {t} L'].iloc[0] for t in ['low', 'mid', 'high']]
    xs = [np.median(inp.sweep_AU[(inp.sweep_AU >= q[i]) & (inp.sweep_AU <= q[i + 1])]) for i in range(3)]
    ys = [r.ul_corr for r in rows]
    xerr = [[xs[i] - max(q[i], 0.5) for i in range(3)], [q[i + 1] - xs[i] for i in range(3)]]
    ax.errorbar(xs, ys, xerr=xerr, yerr=[[0.25 * y for y in ys], [0] * 3], uplims=True, fmt=mk, ms=6, color=col, elinewidth=0.8, label=lab)
    allv = L[L.label == ('total EW' if kind == 'total EW' else 'single cloud (f_dom)')].ul_corr.iloc[0]
    ax.axhline(allv, color=col, lw=0.8, ls='--'); ax.text(52, allv * 1.04, f'all: < {allv:.2f}%', color=INK2, fontsize=8, ha='right', va='bottom')
ax.set_xscale('log'); ax.set_xlim(0.5, 60); ax.set_ylim(0, 4.2)
ax.set_xlabel('transverse sweep over the DR4 baseline [AU]'); ax.set_ylabel('95% upper limit on rms change [%]')
ax.legend(loc='upper left')
save(fig, 'fig5_limits_vs_au')
