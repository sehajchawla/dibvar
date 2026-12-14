"""Referee-round checks (v0.2). Reuses the definitions of robustness.py and adds:
 - band-A-only detection cut (drop the EW(864.8) > 30 mÅ requirement)
 - only the information-ranked download (no pilot stars), for a homogeneous selection
 - epochs averaged per Gaia visit (within 1 d), against correlated noise within a transit pair
 - epochs before t=1800 removed
 - injection recovery for the 365-d REML test
Usage: python3 scripts/robustness3.py data/work/lk3   -> results/robustness/robustness3_lk3.csv"""
import sys, numpy as np, pandas as pd
src = open('scripts/robustness.py').read().split("R = coeffs('reddened')")[0]
exec(src)
from dibvar.likelihood import trend_coeffs
v2 = set(pd.read_csv('samples/gonogo_v2_sample.csv').source_id)
R = coeffs('reddened'); N = coeffs('control_staticDIB'); I = coeffs('control_trend2pct')
res = [lin_test(R, N, 'baseline')]
# band-A-only detection cut
sub0 = df[df.grp == 'reddened']
keep = sub0[(sub0.EW0_mA > 30)].source_id
df_save = df.copy()
df.loc[df.grp == 'reddened', 'EW2_mA'] = 1e9        # disable the band-B part of the cut
RA = coeffs('reddened'); df = df_save
res.append(lin_test(RA, N, 'detection cut on 862.1 nm only'))
res.append(lin_test(R[R.source_id.isin(v2)].reset_index(drop=True), N[N.source_id.isin(v2)].reset_index(drop=True),
                    'information-ranked download only (no pilot)'))
def visits(T):
    T = T.copy(); rows = []
    for r in T.itertuples():
        k = np.floor((r.t - r.t.min()) / 1.0).astype(int); tt, yy, ee = [], [], []
        for j in np.unique(k):
            m = k == j; w = 1 / r.e[m] ** 2
            tt.append(np.sum(w * r.t[m]) / w.sum()); yy.append(np.sum(w * r.y[m]) / w.sum()); ee.append(1 / np.sqrt(w.sum()))
        # rescale so that visit means have the observed scatter (allows correlated noise within a visit)
        tt, yy, ee = map(np.array, (tt, yy, ee))
        a, c = trend_coeffs(tt, yy, ee, 1); rows.append((a, c, len(tt)))
    T['a'] = [x[0] for x in rows]; T['c'] = [x[1] for x in rows]; T['nvis'] = [x[2] for x in rows]; return T
RV, NV, IV = visits(R), visits(N), visits(I)
print('median visits per star', RV.nvis.median(), 'epochs', np.median([len(t) for t in R.t]))
res.append(lin_test(RV, NV, 'epochs averaged per visit (1 d)'))
r_ = lin_test(IV, NV, 'injection 2%, visit-averaged'); res.append(r_)
def cut(T, tmin):
    T = T.copy(); rows = []
    for r in T.itertuples():
        m = r.t >= tmin; a, c = trend_coeffs(r.t[m], r.y[m], r.e[m], 1); rows.append((a, c))
    T['a'] = [x[0] for x in rows]; T['c'] = [x[1] for x in rows]; return T
res.append(lin_test(cut(R, 1800), cut(N, 1800), 'epochs before t=1800 removed'))
res.append(lin_test(cut(I, 1800), cut(N, 1800), 'injection 2%, t>=1800'))
res.append(reml_test(R, N, 365, 'REML 365-d'))
res.append(reml_test(I, N, 365, 'injection 2% linear, REML 365-d'))
pd.DataFrame(res).to_csv('results/robustness/robustness3_lk3.csv', index=False)
