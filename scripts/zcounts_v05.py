"""Per-star trend significances z = a/sqrt(c + b_i) with the additive null bias, on the v0.5 final sample and
the 310 mA static null. Usage: python3 scripts/zcounts_v05.py data/work/lk3 -> results/checks/zcounts_v05.txt"""
import sys, numpy as np
from scipy.stats import norm
src = open('scripts/headline_v05.py').read().split("def neyman")[0]
pre = sys.argv[1]; sys.argv = ['x', pre]; exec(src)
L = []
for lab, a, V in [('reddened (final)', F.a.values, F.c.values + bias_at(F.EW0.values, gabs)), ('static null 310 mA', NA[2], NC[2] + gabs[2])]:
    z = np.abs(a / np.sqrt(V))
    L.append(f"{lab}: N={len(z)} |z|>2.5: {(z>2.5).sum()} (exp {len(z)*2*norm.sf(2.5):.1f})  |z|>3: {(z>3).sum()} (exp {len(z)*2*norm.sf(3):.1f})  |z|>3.5: {(z>3.5).sum()}  max {z.max():.2f}")
print('\n'.join(L)); open('results/checks/zcounts_v05.txt', 'w').write('\n'.join(L) + '\n')
