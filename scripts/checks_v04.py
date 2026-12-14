"""Supporting numbers quoted in the paper that are not produced elsewhere (v0.4 check round).
1. Median sample properties of the final reddened stars.
2. Our template EW(862.1) vs the DR4 voxel map EW at the star's distance (ratio, Spearman).
3. Per-star trend significances z = a/sqrt(c+b), with b the static-null bias (as in incidence.py).
4. Distance and depth of the dominant carrier cell.
Usage: python3 scripts/checks_v04.py data/work/lk3  -> results/checks/checks_v04.txt"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs, mle
pre = sys.argv[1]; out = []
p = lambda s: (print(s), out.append(s))
st = pd.read_csv(pre + '_stars.csv'); R0 = st[st.grp == 'reddened']
df, S = load(pre)
R = linear_coeffs(df, S, 'reddened'); N = linear_coeffs(df, S, 'control_staticDIB')
fin = R0[R0.source_id.isin(R.source_id)]
p(f"final reddened N={len(fin)}: median EW={fin.EW0_mA.median():.1f} mA, G_RVS={fin.grvs_mag.median():.2f}, "
  f"Teff={fin.teff.median():.0f}, E(BP-RP)={fin.ebpminrp.median():.2f}, epochs={fin.n.median():.0f}")
# 2. EW vs voxel map
v = pd.read_csv('data/ism_voxels.csv'); v = v[(v.flags8621 <= 3) & np.isfinite(v.ew8621int)]
fin = fin.assign(healpix=(fin.source_id // 2**35 // 4**6).astype(int), d=1 / fin.parallax)
rat, ours, theirs = [], [], []
for r in fin.itertuples():
    q = v[v.healpix == r.healpix].sort_values('dc')
    if len(q) < 2 or not np.isfinite(r.d) or r.d <= 0 or r.d > q.dc.max() + 0.5: continue
    m = 1e4 * np.interp(r.d, q.dc.values, q.ew8621int.values)          # nm -> mA
    if m > 0: ours.append(r.EW0_mA); theirs.append(m)
ours, theirs = np.array(ours), np.array(theirs); rt = ours / theirs
p(f"EW vs DR4 map: N={len(rt)}, median ratio={np.median(rt):.2f} (16-84%: {np.percentile(rt,16):.2f}-{np.percentile(rt,84):.2f}), "
  f"Spearman={spearmanr(ours, theirs)[0]:.2f}; median |log ratio| -> {100*(np.exp(np.median(np.abs(np.log(rt))))-1):.0f}%")
# 3. per-star z (superseded: see scripts/zcounts_v05.py, which uses the additive null bias)
G = np.linspace(-0.0045, 0.012, 3301); b = mle(N.a.values, N.c.values, np.ones(len(N)), G)
for name, T in [('reddened', R), ('static null', N)]:
    for lab, z in [('a/sqrt(c+b)', T.a / np.sqrt(T.c + b)), ('a/sqrt(c)', T.a / np.sqrt(T.c))]:
        az = np.abs(z)
        p(f"{name:12s} {lab:12s} N={len(T)}  |z|>2.5: {(az>2.5).sum()}  |z|>3: {(az>3).sum()}  |z|>3.5: {(az>3.5).sum()}  max {az.max():.2f}")
p(f"null bias b={b:.2e}")
# 4. dominant cell
cd = pd.read_csv(pre + '_clouddist.csv'); cd = cd[cd.ok & cd.source_id.isin(R.source_id)]
p(f"cloud profiles: N={len(cd)}; Ddom quartiles [pc] {cd.Ddom_pc.quantile([.1,.25,.5,.75,.9]).round(0).tolist()}; "
  f"D50 quartiles {cd.D50_pc.quantile([.25,.5,.75]).round(0).tolist()}; f_dom median {cd.f_dom.median():.2f}")
open('results/checks/checks_v04.txt', 'w').write('\n'.join(out) + '\n')
