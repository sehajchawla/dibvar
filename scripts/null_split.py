"""Calibration of the test statistic (referee check, v0.2): split the static-DIB null at random into a
pseudo-reddened half and a pseudo-null half, run the headline estimator, and record the significance and UL.
Under correct calibration the significance is ~N(0,1) and 5% of splits exceed 1.645.
Usage: python3 scripts/null_split.py data/work/lk3 [nsplit]  -> results/robustness/null_split_lk3.csv"""
import sys, numpy as np, pandas as pd
src = open('scripts/robustness.py').read().split("R = coeffs('reddened')")[0]
exec(src)
NB = 200; nsplit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
N = coeffs('control_staticDIB'); rs = np.random.default_rng(11); out = []
import contextlib, io
for i in range(nsplit):
    p = rs.permutation(len(N)); A = N.iloc[p[:185]].reset_index(drop=True); B = N.iloc[p[185:]].reset_index(drop=True)
    with contextlib.redirect_stdout(io.StringIO()): r = lin_test(A, B, f'split {i}')
    out.append(r)
o = pd.DataFrame(out); o.to_csv('results/robustness/null_split_lk3.csv', index=False)
print('splits', len(o), 'mean sig %.2f sd %.2f  frac>1.645 %.3f  median UL %.2f%%' % (o.sig.mean(), o.sig.std(), (o.sig > 1.645).mean(), o.ul_pct.median()))
