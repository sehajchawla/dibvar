"""Profile-likelihood upper limit on f_slow, as a check on the bootstrap limit.
Reddened: a_i ~ N(0, c_i + b + G); static null: a_j ~ N(0, c_j + b); b (null bias) profiled out.
One-sided 95% limit where 2*dlnL = 2.71. Usage: python3 scripts/profile_likelihood.py data/work/lk3"""
import sys, numpy as np
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs
df, S = load(sys.argv[1])
R = linear_coeffs(df, S, 'reddened'); N = linear_coeffs(df, S, 'control_staticDIB')
def ll(a, v): return -0.5 * np.sum(a**2 / v + np.log(v))
Gs = np.linspace(-1.5e-4, 1.5e-3, 1651); Bs = np.linspace(-1e-4, 6e-4, 1401)
prof = []
for G in Gs:
    best = -np.inf
    for b in Bs:
        vr, vn = R.c.values + b + G, N.c.values + b
        if (vr <= 0).any() or (vn <= 0).any(): continue
        best = max(best, ll(R.a.values, vr) + ll(N.a.values, vn))
    prof.append(best)
prof = np.array(prof); prof -= prof.max(); i = np.argmax(prof)
j = i + np.argmax(prof[i:] < -1.355)
f = lambda G: 100 * np.sqrt(max(G, 0) / 3)
line = f"profile likelihood: G_hat={Gs[i]:.2e}, 95% UL G<{Gs[j]:.2e} -> f_slow<{f(Gs[j]):.2f}% raw, {1.112*f(Gs[j]):.2f}% corrected"
print(line); open('results/checks/profile_likelihood.txt', 'w').write(line + '\n')
