"""Per-cell rms limits with the v0.4 conventions (true-EW normalisation, real-band recovery), both without null
subtraction (conservative) and with the additive null bias. Also flags8621<=1 profiles.
Usage: python3 scripts/cells_v04.py data/work/lk3 -> results/checks/cells_v04.txt"""
import sys, numpy as np, pandas as pd
src = open('scripts/headline_v04.py').read().split("a, V0 = limit(R, gabs)")[0]
sys.argv = [sys.argv[0], sys.argv[1], '2000']; exec(src)
out = []; Kc = Kpop; f = lambda G: 100 * np.sqrt(max(G, 0) / 3)
ir = rng.integers(0, len(R), (2000, len(R)))
for tag, cdf in [('flags<=3', pre + '_clouddist.csv'), ('flags<=1', pre.replace('lk3', 'lk3f1') + '_clouddist.csv')]:
    cd = pd.read_csv(cdf); cd = cd[cd.ok].set_index('source_id')
    T = R[R.source_id.isin(cd.index)].reset_index(drop=True); fd = cd.f_dom.reindex(T.source_id).values; H = cd.H.reindex(T.source_id).values
    jj = rng.integers(0, len(T), (2000, len(T)))
    for lab, s in [('dominant cell', fd**2), ('independent cells', H)]:
        for sub in ['none', 'additive']:
            bias = 0 if sub == 'none' else bias_at(T.EW0.values, gabs)
            a = T.a.values / T.EWt.values; V0 = (T.c.values + bias) / T.EWt.values**2
            GB = np.array([mle(a[k], V0[k], s[k])[0] for k in jj])
            say(f"{tag} N={len(T)} {lab:17s} null subtraction={sub:8s}: rms < {f(np.percentile(GB, 95))/Kc:.2f}%")
open('results/checks/cells_v04.txt', 'w').write('\n'.join(out[-8:]) + '\n')
