"""Carrier distance along each sightline from the Gaia DR4 voxel-stacked DIB profiles
(gaiadr4.interstellar_medium_params, HEALPix level 6, 0.1-0.5 kpc distance bins).
For each star: take its pixel's integrated EW(862.1) vs distance, voxels with flags8621 <= MAXFLAG, d <= d_star;
enforce monotonicity (weighted isotonic regression); the increments give the distance distribution of the carriers.
Outputs per star: D50 (EW-weighted median carrier distance), D_dom (distance of the largest increment),
f_dom (fraction of the EW in that increment), H = sum_k w_k^2 over the increment fractions w_k
(if each cell varies independently with fractional rms g_c, the total EW varies with rms g_c*sqrt(H)), n_vox, ok.
Usage: python3 scripts/cloud_distance.py data/work/lk3 [maxflag]"""
import sys, numpy as np, pandas as pd
pre = sys.argv[1]; MAXFLAG = int(sys.argv[2]) if len(sys.argv) > 2 else 3

def pava(y, w):
    y, w = list(map(float, y)), list(map(float, w)); blocks = [[y[i], w[i], 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]; W = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / W, W, a[2] + b[2]]; del blocks[i + 1]; i = max(i - 1, 0)
        else: i += 1
    return np.concatenate([[b[0]] * b[2] for b in blocks])

v = pd.read_csv('data/ism_voxels.csv')
v = v[(v.flags8621 <= MAXFLAG) & np.isfinite(v.ew8621int)].sort_values(['healpix', 'dc'])
st = pd.read_csv(pre + '_stars.csv')
sw = pd.read_csv(pre + '_sweep.csv')
st = sw[['source_id']].merge(st[['source_id', 'parallax', 'EW0_mA']], on='source_id')
st['healpix'] = (st.source_id // 2**35 // 4**6).astype(int)
out = []
for r in st.itertuples():
    d = 1.0 / r.parallax                                        # kpc
    p = v[(v.healpix == r.healpix) & (v.dc <= d + 0.05)]
    if len(p) < 3:
        out.append((r.source_id, np.nan, np.nan, np.nan, np.nan, len(p), False)); continue
    err = np.clip((p.ew8621int_upper - p.ew8621int_lower).values / 2, 1e-4, None)
    y = np.concatenate([[0.0], pava(p.ew8621int.values, 1 / err**2)])
    x = np.concatenate([[0.0], p.dc.values])
    inc = np.diff(y); xm = 0.5 * (x[1:] + x[:-1])
    if inc.sum() <= 0:
        out.append((r.source_id, np.nan, np.nan, np.nan, np.nan, len(p), False)); continue
    cdf = np.cumsum(inc) / inc.sum()
    D50 = np.interp(0.5, cdf, xm); k = np.argmax(inc)
    w = inc / inc.sum()
    out.append((r.source_id, D50 * 1e3, xm[k] * 1e3, w[k], np.sum(w**2), len(p), True))
o = pd.DataFrame(out, columns=['source_id', 'D50_pc', 'Ddom_pc', 'f_dom', 'H', 'n_vox', 'ok'])
o = o.merge(st[['source_id', 'parallax']], on='source_id'); o['x50'] = o.D50_pc / (1e3 / o.parallax)
o.to_csv(pre + '_clouddist.csv', index=False)
g = o[o.ok]
print(f"{len(g)}/{len(o)} stars with a usable voxel profile (flags<={MAXFLAG})")
print("D50 [pc] quartiles:", g.D50_pc.quantile([.25, .5, .75]).round(0).tolist())
print("D50/d_star quartiles:", g.x50.quantile([.25, .5, .75]).round(2).tolist())
print("H = sum w^2 quartiles (1/H = effective number of independent cells):", g.H.quantile([.25, .5, .75]).round(3).tolist())
print("f_dom quartiles:", g.f_dom.quantile([.25, .5, .75]).round(2).tolist())
