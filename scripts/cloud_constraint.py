"""Per-cloud slow-variability limits (band A, linear trend) using the Gaia DR4 voxel DIB profiles.
Models (scale s_i multiplying the per-cloud variance G; f_cloud^2 = G/3):
  total : s = 1                (whole sightline EW varies coherently; reproduces slow_constraint.py)
  single: s = f_dom^2          (only the dominant 100-pc cell varies; conservative per-cloud limit)
  indep : s = H = sum w_k^2    (every cell varies independently with the same rms)
  sweep : s = f_dom^2 (L/10AU)^(2 alpha), alpha in ALPHAS   (structure-function law; limit on rms at 10 AU)
and the single model in terciles of the sweep L. Null: static-DIB controls are given (f_dom, H, L) drawn at
random from the reddened stars (redrawn in every bootstrap), so the null bias is mapped through the same
scales. Correction for pipeline loss: injection recovery (2% total-EW trend -> rec), f_true = f_meas * 2/rec.
Usage: python3 scripts/cloud_constraint.py data/work/lk3"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs, mle

pre = sys.argv[1]; NB = 2000; ALPHAS = [0.0, 1 / 3, 5 / 6, 1.0]
df, S = load(pre)
R = linear_coeffs(df, S, 'reddened'); N = linear_coeffs(df, S, 'control_staticDIB')
I = linear_coeffs(df, S, 'control_trend2pct')
cd = pd.read_csv(pre + '_clouddist.csv'); sw = pd.read_csv(pre + '_sweep_dr4.csv')
R = R.merge(cd[['source_id', 'f_dom', 'H']], on='source_id').merge(sw[['source_id', 'sweep_AU']], on='source_id')
R = R[np.isfinite(R.f_dom)].reset_index(drop=True)
print(f"reddened with voxel profile: {len(R)}; static null: {len(N)}; injection set: {len(I)}")

G1 = np.linspace(-0.0045, 0.012, 3301)
rec2 = mle(I.a.values, I.c.values, np.ones(len(I)), G1) / 3 - mle(N.a.values, N.c.values, np.ones(len(N)), G1) / 3
corr = 2.0 / (100 * np.sqrt(rec2))
print(f"injection: 2% total-EW trend recovered as {100*np.sqrt(rec2):.2f}% -> correction factor {corr:.3f}")

rng = np.random.default_rng(11)
def scales(tab, model, alpha=0.0):
    if model == 'total': return np.ones(len(tab))
    if model == 'single': return tab.f_dom.values ** 2
    if model == 'indep': return tab.H.values
    if model == 'sweep': return tab.f_dom.values ** 2 * (tab.sweep_AU.values / 10.0) ** (2 * alpha)

def run(model, sel=None, alpha=0.0, label=None, G=None):
    Rs = R if sel is None else R[sel].reset_index(drop=True)
    sR = scales(Rs, model, alpha)
    if G is None:
        G = np.linspace(-0.0045, 0.012, 3301) / max(np.median(sR), 1e-3)
    def null_mle(idx):
        donors = Rs.iloc[rng.integers(0, len(Rs), len(idx))]
        return mle(N.a.values[idx], N.c.values[idx], scales(donors, model, alpha), G)
    m = mle(Rs.a.values, Rs.c.values, sR, G) - np.mean([null_mle(np.arange(len(N))) for _ in range(50)])
    diff = []
    for _ in range(NB):
        i = rng.integers(0, len(Rs), len(Rs)); j = rng.integers(0, len(N), len(N))
        diff.append(mle(Rs.a.values[i], Rs.c.values[i], sR[i], G) - null_mle(j))
    diff = np.array(diff); sd = diff.std()
    ul = np.sqrt(max(np.percentile(diff, 95), 0) / 3)
    if np.percentile(diff, 95) >= 0.98 * G[-1]: print(f"  WARNING: {label} limit at grid edge")
    res = dict(label=label or model, n=len(Rs), f2=m / 3, f2_sd=sd / 3, sig=m / sd, ul=100 * ul, ul_corr=100 * ul * corr,
               med_sweep=float(np.median(Rs.sweep_AU)), alpha=alpha)
    print(f"{res['label']:22s} n={res['n']:3d}  f2={res['f2']:+.6f}±{res['f2_sd']:.6f} ({res['sig']:+.2f}σ)  "
          f"95% UL {res['ul']:.2f}%  corrected {res['ul_corr']:.2f}%")
    return res

out = [run('total', label='total EW'), run('single', label='single cloud (f_dom)'), run('indep', label='indep. cells (H)')]
for a in ALPHAS:
    out.append(run('sweep', alpha=a, label=f'sweep law alpha={a:.2f}'))
q = R.sweep_AU.quantile([1 / 3, 2 / 3]).values
for lab, m in [('low', R.sweep_AU <= q[0]), ('mid', (R.sweep_AU > q[0]) & (R.sweep_AU <= q[1])), ('high', R.sweep_AU > q[1])]:
    out.append(run('single', sel=m.values, label=f'single cloud, {lab} L'))
    out.append(run('total', sel=m.values, label=f'total EW, {lab} L'))
pd.DataFrame(out).to_csv(pre + '_cloud_limits.csv', index=False)
R.to_csv(pre + '_cloud_inputs.csv', index=False)
