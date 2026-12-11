"""Injection recovery across amplitudes and shapes: for each control_trend*/control_step* group, the null-subtracted
MLE of f_slow (linear model) and of the REML 365-d any-shape model, with bootstrap spread.
Usage: python3 scripts/injection_scan.py data/work/<prefix> [data/work/<prefix2> ...]"""
import sys, re, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs, mle
G = np.linspace(-0.0045, 0.02, 4901); rng = np.random.default_rng(2); rows = []
for pre in sys.argv[1:]:
    df, S = load(pre)
    N = linear_coeffs(df, S, 'control_staticDIB')
    fN = mle(N.a.values, N.c.values, np.ones(len(N)), G)
    for g in sorted(x for x in df.grp.unique() if re.match(r'control_(trend|step)\d+pct', x)):
        I = linear_coeffs(df, S, g); amp = int(re.findall(r'\d+', g)[0]) / 100
        f = lambda T, i: mle(T.a.values[i], T.c.values[i], np.ones(len(i)), G)
        m = f(I, np.arange(len(I))) - fN
        b = [f(I, rng.integers(0, len(I), len(I))) - f(N, rng.integers(0, len(N), len(N))) for _ in range(300)]
        rec = np.sqrt(max(m / 3, 0)); lo, hi = [np.sqrt(max(x / 3, 0)) for x in np.percentile(b, [16, 84])]
        print(f"{g:22s} injected {100*amp:.0f}% rms -> recovered {100*rec:.2f}% (68%: {100*lo:.2f}-{100*hi:.2f}), ratio {rec/amp:.2f}")
        rows.append(dict(group=g, injected=amp, recovered=rec, lo=lo, hi=hi))
pd.DataFrame(rows).to_csv('results/robustness/injection_scan.csv', index=False)
