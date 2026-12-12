"""Bias of f_dom and H from isotonic regression of noisy voxel profiles (referee check, v0.2).
For each star: (a) truth = its own isotonic fit; (b) truth = a smooth profile (EW rising linearly with distance up to
the star, i.e. carriers uniformly spread). Re-noise the voxels with their quoted errors, refit, and compare.
Usage: python3 scripts/fdom_bias.py data/work/run"""
import sys, numpy as np, pandas as pd
src = open('scripts/cloud_distance.py').read()
exec(src.split("v = pd.read_csv")[0])              # pava()
pre = sys.argv[1]; rng = np.random.default_rng(3)
v = pd.read_csv('data/ism_voxels.csv'); v = v[(v.flags8621 <= 3) & np.isfinite(v.ew8621int)].sort_values(['healpix', 'dc'])
cd = pd.read_csv(pre + '_clouddist.csv'); cd = cd[cd.ok]
def stats(yv, x, err):
    y = np.concatenate([[0.0], pava(yv, 1 / err**2)]); inc = np.diff(y)
    if inc.sum() <= 0: return np.nan, np.nan
    w = inc / inc.sum(); return w.max(), np.sum(w**2)
rows = []
for r in cd.itertuples():
    hp = int(r.source_id // 2**35 // 4**6); d = 1 / r.parallax
    p = v[(v.healpix == hp) & (v.dc <= d + 0.05)]
    err = np.clip((p.ew8621int_upper - p.ew8621int_lower).values / 2, 1e-4, None)
    x = p.dc.values
    truth_iso = pava(p.ew8621int.values, 1 / err**2)
    truth_lin = truth_iso[-1] * x / x[-1]
    for name, tr in (('iso', truth_iso), ('smooth', truth_lin)):
        f0, h0 = stats(tr, x, np.full_like(err, 1e-6) + err * 1e-6)
        sims = [stats(tr + rng.normal(0, err), x, err) for _ in range(30)]
        f1, h1 = np.nanmedian(sims, 0)
        rows.append((r.source_id, name, f0, f1, h0, h1))
o = pd.DataFrame(rows, columns=['source_id', 'truth', 'fdom_true', 'fdom_fit', 'H_true', 'H_fit'])
o.to_csv('results/au/fdom_bias.csv', index=False)
for name, g in o.groupby('truth'):
    print(name, 'median f_dom true %.3f fit %.3f ratio %.2f | H true %.3f fit %.3f ratio %.2f' % (
        g.fdom_true.median(), g.fdom_fit.median(), (g.fdom_fit / g.fdom_true).median(),
        g.H_true.median(), g.H_fit.median(), (g.H_fit / g.H_true).median()))
