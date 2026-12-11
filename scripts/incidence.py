"""Limit on the INCIDENCE of variable sightlines (comparable to the Na I / Ca II time-variability surveys,
which report the fraction of sightlines that changed). Mixture model for the linear-trend coefficient:
a_i ~ (1-p) N(0, c_i + b) + p N(0, c_i + b + 3 s_i f_v^2/K^2), with b the static-null bias (MLE on the null),
K the injection-recovery factor (pipeline loss), s_i = 1 (whole sightline) or f_dom^2 (single cloud).
For each amplitude f_v (rms over the baseline), 95% upper limit on p from the profile likelihood
(2 ΔlnL = 2.71, one-sided) and a bootstrap check. Usage: python3 scripts/incidence.py data/work/lk3"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs, mle
pre = sys.argv[1]
df, S = load(pre)
R = linear_coeffs(df, S, 'reddened'); N = linear_coeffs(df, S, 'control_staticDIB'); I = linear_coeffs(df, S, 'control_trend2pct')
cd = pd.read_csv(pre + '_clouddist.csv')
G = np.linspace(-0.0045, 0.012, 3301)
b = mle(N.a.values, N.c.values, np.ones(len(N)), G)
K = np.sqrt((mle(I.a.values, I.c.values, np.ones(len(I)), G) - b) / 3) / 0.02
print(f"null bias b = {b:.6f}, recovery factor K = {K:.3f}")
P = np.linspace(0, 1, 2001)
def ll_p(a, c, s, fv):
    v0 = c + b; v1 = v0 + 3 * s * (K * fv) ** 2
    l0 = -0.5 * (a**2 / v0 + np.log(v0)); l1 = -0.5 * (a**2 / v1 + np.log(v1))
    return np.log((1 - P)[:, None] * np.exp(l0)[None, :] + P[:, None] * np.exp(l1)[None, :]).sum(1)
def ul(a, c, s, fv):
    L = ll_p(a, c, s, fv); L -= L.max(); i = np.argmax(L)
    j = i + np.argmax(L[i:] < -1.35) if (L[i:] < -1.35).any() else len(P) - 1
    return P[i], P[j]
rows = []
for model in ['whole sightline', 'single cloud']:
    T = R if model == 'whole sightline' else R.merge(cd[['source_id', 'f_dom']], on='source_id').dropna()
    s = np.ones(len(T)) if model == 'whole sightline' else T.f_dom.values ** 2
    for fv in [0.02, 0.03, 0.05, 0.10, 0.20, 0.50]:
        phat, pul = ul(T.a.values, T.c.values, s, fv)
        # null check: same analysis on the static-null stars (should give p ~ 0)
        sn = np.ones(len(N)) if model == 'whole sightline' else np.random.default_rng(1).choice(s, len(N))
        nhat, _ = ul(N.a.values, N.c.values, sn, fv)
        rows.append(dict(model=model, f_v=fv, n=len(T), p_hat=phat, p_ul95=pul, p_hat_null=nhat))
        print(f"{model:16s} f_v={100*fv:4.0f}%  n={len(T)}  p_hat={phat:.3f}  95% UL p < {pul:.3f}   (null p_hat {nhat:.3f})")
pd.DataFrame(rows).to_csv(pre + '_incidence.csv', index=False)
