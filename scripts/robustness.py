"""Robustness tests for the headline slow-variability limit (band A, 862.1 nm), one per anticipated objection.
Each test re-runs the null-subtracted linear-trend MLE with bootstrap, on a subset or with a changed setting,
and the binned (REML) test for non-monotonic changes. Writes data/work/<prefix>_robustness.csv.
Usage: python3 scripts/robustness.py data/work/lk3"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, mle
from dibvar.likelihood import prepare, trend_coeffs
pre = sys.argv[1]; NB = 1000
df, S = load(pre)
G = np.linspace(-0.0045, 0.012, 3301)
rng = np.random.default_rng(5)

def coeffs(grp, clip=5.0, order=1, ewmin=30):
    sub = df[df.grp == grp]
    if grp == 'reddened': sub = sub[(sub.EW0_mA > ewmin) & (sub.EW2_mA > ewmin)]
    out = []
    for r in sub.itertuples():
        t, d, sig, _ = prepare(S[(r.source_id, grp)]['A'], r.EW0_mA, r.k, clip=clip)
        if len(d) < 12: continue
        a, cov = trend_coeffs(t, d / r.EW0_mA, sig / r.EW0_mA, order)
        out.append(dict(source_id=r.source_id, a=a, c=cov, t=t, y=d / r.EW0_mA, e=sig / r.EW0_mA, nclip=None))
    return pd.DataFrame(out).merge(sub[['source_id', 'teff', 'vbroad', 'grvs_mag', 'parallax', 'ag', 'EW0_mA', 'corr_dE_beta']], on='source_id')

def lin_ll_mle(tab, idx, w=None):
    a = np.array([x[0] for x in tab.a.values[idx]]); c = np.array([x[0, 0] for x in tab.c.values[idx]])
    return mle(a, c, np.ones(len(a)), G)

def lin_test(R, N, label, wN=None):
    m = lin_ll_mle(R, np.arange(len(R))) - lin_ll_mle(N, np.arange(len(N)))
    pN = None if wN is None else wN / wN.sum()
    d = np.array([lin_ll_mle(R, rng.integers(0, len(R), len(R))) - lin_ll_mle(N, rng.choice(len(N), len(N), p=pN)) for _ in range(NB)])
    ul = 100 * np.sqrt(max(np.percentile(d, 95), 0) / 3)
    print(f"{label:44s} nR={len(R):3d} nN={len(N):3d}  f2={m/3:+.6f}±{d.std()/3:.6f} ({m/d.std():+.2f}σ)  UL {ul:.2f}%")
    return dict(test=label, nR=len(R), nN=len(N), f2=m / 3, f2_sd=d.std() / 3, sig=m / d.std(), ul_pct=ul)

# binned (REML) test: variance of ~180-d bin means about the star mean, any shape of slow change
GB = np.linspace(-0.002, 0.01, 1201)
def reml_ll(t, y, e, binw):
    if binw > 0:
        k = np.floor((t - t.min()) / binw).astype(int); m, s = [], []
        for j in np.unique(k):
            w = 1 / e[k == j] ** 2; m.append(np.sum(w * y[k == j]) / w.sum()); s.append(1 / np.sqrt(w.sum()))
        m, s = np.array(m), np.array(s)
    else:
        m, s = y, e
    if len(m) < 3: return None
    V = s[:, None] ** 2 + GB[None, :]
    ok = V > 0; V = np.where(ok, V, 1)
    W = 1 / V; mu = (W * m[:, None]).sum(0) / W.sum(0)
    ll = -0.5 * (np.log(V).sum(0) + np.log(W.sum(0)) + (W * (m[:, None] - mu) ** 2).sum(0))
    return np.where(ok.all(0), ll, -np.inf)
def reml_test(R, N, binw, label):
    LR = np.array([x for x in (reml_ll(r.t, r.y, r.e, binw) for r in R.itertuples()) if x is not None])
    LN = np.array([x for x in (reml_ll(r.t, r.y, r.e, binw) for r in N.itertuples()) if x is not None])
    f = lambda L: GB[np.argmax(L.sum(0))]
    m = f(LR) - f(LN)
    d = np.array([f(LR[rng.integers(0, len(LR), len(LR))]) - f(LN[rng.integers(0, len(LN), len(LN))]) for _ in range(NB)])
    ul = 100 * np.sqrt(max(np.percentile(d, 95), 0))
    print(f"{label:44s} nR={len(LR):3d} nN={len(LN):3d}  var={m:+.6f}±{d.std():.6f} ({m/d.std():+.2f}σ)  UL rms {ul:.2f}%  [null MLE {f(LN):.6f}]")
    return dict(test=label, nR=len(LR), nN=len(LN), f2=m, f2_sd=d.std(), sig=m / d.std(), ul_pct=ul)

R = coeffs('reddened'); N = coeffs('control_staticDIB'); I = coeffs('control_trend2pct')
for T in (R, N, I):
    T['MG'] = T.grvs_mag + 5 * np.log10(T.parallax / 100) - 0.6 * T.ag.fillna(0)   # rough absolute G_RVS
res = [lin_test(R, N, 'baseline (linear, clip 5σ)')]
R8, N8 = coeffs('reddened', clip=8), coeffs('control_staticDIB', clip=8)
res.append(lin_test(R8, N8, 'clip 8σ'))
Rnc, Nnc = coeffs('reddened', clip=1e9), coeffs('control_staticDIB', clip=1e9)
res.append(lin_test(Rnc, Nnc, 'no outlier clipping'))
for lo, hi in [(10000, 15000), (15000, 60000)]:
    res.append(lin_test(R[R.teff.between(lo, hi)], N[N.teff.between(lo, hi)], f'Teff {lo/1e3:.0f}-{hi/1e3:.0f} kK'))
mcut = np.nanmedian(R.MG)
res.append(lin_test(R[R.MG < mcut], N[N.MG < mcut], f'luminous half (M_GRVS < {mcut:.1f})'))
res.append(lin_test(R[R.MG >= mcut], N[N.MG >= mcut], f'fainter half (M_GRVS >= {mcut:.1f})'))
vcut = np.nanmedian(R.vbroad)
res.append(lin_test(R[R.vbroad < vcut], N[N.vbroad < vcut], f'vbroad < {vcut:.0f} km/s'))
res.append(lin_test(R[R.vbroad >= vcut], N[N.vbroad >= vcut], f'vbroad >= {vcut:.0f} km/s'))
# null reweighted to the reddened distribution in (Teff, G_RVS, M_GRVS)
from scipy.stats import gaussian_kde
X = lambda T: np.vstack([T.teff / 1e3, T.grvs_mag, T.MG.fillna(np.nanmedian(T.MG))])
w = gaussian_kde(X(R))(X(N)) / gaussian_kde(X(N))(X(N))
res.append(lin_test(R, N, 'null reweighted to reddened (Teff, G, M)', wN=np.clip(w, 0, np.percentile(w, 99))))
info = np.array([1 / x[0, 0] for x in R.c.values]); top = np.argsort(-info)[:10]
res.append(lin_test(R.drop(R.index[top]).reset_index(drop=True), N, 'drop 10 most informative sightlines'))
res.append(lin_test(R[R.EW0_mA > 100].reset_index(drop=True), N, 'EW > 100 mÅ only'))
# early epochs excluded
def cut(T, tmin):
    T = T.copy(); rows = []
    for r in T.itertuples():
        m = r.t >= tmin; a, c = trend_coeffs(r.t[m], r.y[m], r.e[m], 1); rows.append((a, c))
    T['a'] = [x[0] for x in rows]; T['c'] = [x[1] for x in rows]; return T
res.append(lin_test(cut(R, 1720), cut(N, 1720), 'epochs before t=1720 (first ~2 mo) removed'))
# non-monotonic slow changes and epoch-to-epoch scatter
for bw, lab in [(180, 'REML 180-d bins (any slow shape)'), (365, 'REML 365-d bins'), (0, 'REML single epochs (white)')]:
    res.append(reml_test(R, N, bw, lab))
    if bw == 180:
        rec = reml_test(I, N, bw, '  injection 2% linear, REML 180-d')
        res.append(rec)
pd.DataFrame(res).to_csv(pre + '_robustness.csv', index=False)
# per-epoch dEW vs stellar-RV correlation: reddened vs null
from scipy.stats import ks_2samp
print('corr(dEW, beta) median red %.3f null %.3f  KS p=%.3f' % (R.corr_dE_beta.median(), N.corr_dE_beta.median(), ks_2samp(R.corr_dE_beta.dropna(), N.corr_dE_beta.dropna()).pvalue))
