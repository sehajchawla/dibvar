"""Follow-up robustness tests needing per-epoch nuisance terms (run on a prefix produced after Dec 11 that
stores beta/gamma/kappa per epoch):
 1. symmetric binary cut: null restricted to rv_amplitude_robust <= 40 km/s, as for the reddened stars
 2. per-star decorrelation of dEW against the fitted stellar shift beta (and gamma, kappa), then the linear
    and REML (white, 180-d) tests again: does the epoch-scatter excess vanish?
 3. luminous reddened stars (no luminous controls exist) against the full null
 4. the binary-flagged reddened stars (rv amplitude > 40) with a binary-flagged null: an independent sample
Usage: python3 scripts/robustness2.py data/work/lk4"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, mle
from dibvar.likelihood import star_lambda, trend_coeffs
pre = sys.argv[1]; NB = 1000
df, S = load(pre)
G = np.linspace(-0.0045, 0.012, 3301); GB = np.linspace(-0.002, 0.01, 1201)
rng = np.random.default_rng(9)
red_sb1 = df[df.grp == 'reddened_SB1']
if len(red_sb1):   # k for the binary sample: same Teff-bin calibration
    pass

def star(sid, grp, k, EW, decor=False, clip=5.0):
    s = S[(sid, grp)]['A']; lam = star_lambda(s['C'], s['Ce'])
    t, d, e = s['t'], s['d'].astype(float), s['e']; sig = k * lam * e
    X = np.c_[s['beta'], s['gam'], s['kap']]
    ok = np.isfinite(d) & np.isfinite(sig) & (sig > 0) & np.isfinite(X).all(1)
    t, d, sig, X = t[ok], d[ok], sig[ok], X[ok]
    m = np.abs((d - np.median(d)) / sig) < clip
    t, d, sig, X = t[m], d[m], sig[m], X[m]
    if len(d) < 12: return None
    if decor:   # weighted regression of d on [1, beta, gamma, kappa]; keep residuals (+ mean)
        A = np.c_[np.ones(len(d)), (X - X.mean(0)) / (X.std(0) + 1e-12)]; W = 1 / sig ** 2
        coef = np.linalg.lstsq(A * np.sqrt(W)[:, None], d * np.sqrt(W), rcond=None)[0]
        d = d - A[:, 1:] @ coef[1:]
    y, e = d / EW, sig / EW
    a, c = trend_coeffs(t, y, e, 1)
    return dict(source_id=sid, a=a[0], c=c[0, 0], t=t, y=y, e=e)

def table(grp, decor=False, ewmin=30, extra=None):
    sub = df[df.grp == grp]
    if grp.startswith('reddened'): sub = sub[(sub.EW0_mA > ewmin) & (sub.EW2_mA > ewmin)]
    if extra is not None: sub = sub[extra(sub)]
    rows = [star(r.source_id, grp, r.k, r.EW0_mA, decor) for r in sub.itertuples()]
    return pd.DataFrame([r for r in rows if r is not None])

def lin(R, N, label):
    f = lambda T, i: mle(T.a.values[i], T.c.values[i], np.ones(len(i)), G)
    m = f(R, np.arange(len(R))) - f(N, np.arange(len(N)))
    d = np.array([f(R, rng.integers(0, len(R), len(R))) - f(N, rng.integers(0, len(N), len(N))) for _ in range(NB)])
    ul = 100 * np.sqrt(max(np.percentile(d, 95), 0) / 3)
    print(f"{label:52s} nR={len(R):3d} nN={len(N):3d} f2={m/3:+.6f}±{d.std()/3:.6f} ({m/d.std():+.2f}σ) UL {ul:.2f}%")
    return dict(test=label, nR=len(R), nN=len(N), f2=m / 3, f2_sd=d.std() / 3, sig=m / d.std(), ul_pct=ul)

def reml(R, N, binw, label):
    def ll(t, y, e):
        if binw > 0:
            k = np.floor((t - t.min()) / binw).astype(int); m, s = [], []
            for j in np.unique(k):
                w = 1 / e[k == j] ** 2; m.append(np.sum(w * y[k == j]) / w.sum()); s.append(1 / np.sqrt(w.sum()))
            y, e = np.array(m), np.array(s)
        if len(y) < 3: return None
        V = e[:, None] ** 2 + GB[None, :]; ok = (V > 0).all(0); V = np.where(V > 0, V, 1)
        W = 1 / V; mu = (W * y[:, None]).sum(0) / W.sum(0)
        return np.where(ok, -0.5 * (np.log(V).sum(0) + np.log(W.sum(0)) + (W * (y[:, None] - mu) ** 2).sum(0)), -np.inf)
    LR = np.array([x for x in (ll(r.t, r.y, r.e) for r in R.itertuples()) if x is not None])
    LN = np.array([x for x in (ll(r.t, r.y, r.e) for r in N.itertuples()) if x is not None])
    f = lambda L: GB[np.argmax(L.sum(0))]
    m = f(LR) - f(LN)
    d = np.array([f(LR[rng.integers(0, len(LR), len(LR))]) - f(LN[rng.integers(0, len(LN), len(LN))]) for _ in range(NB)])
    ul = 100 * np.sqrt(max(np.percentile(d, 95), 0))
    print(f"{label:52s} nR={len(LR):3d} nN={len(LN):3d} var={m:+.6f}±{d.std():.6f} ({m/d.std():+.2f}σ) UL rms {ul:.2f}%")
    return dict(test=label, nR=len(LR), nN=len(LN), f2=m, f2_sd=d.std(), sig=m / d.std(), ul_pct=ul)

res = []
R, N = table('reddened'), table('control_staticDIB')
res.append(lin(R, N, 'baseline (this run)'))
res.append(reml(R, N, 0, 'REML white, baseline'))
res.append(reml(R, N, 180, 'REML 180-d, baseline'))
lowamp = lambda s: s.rv_amplitude_robust <= 40
Nlo = table('control_staticDIB', extra=lowamp)
res.append(lin(R, Nlo, 'null restricted to rv_amp <= 40 (symmetric cut)'))
res.append(reml(R, Nlo, 0, 'REML white, symmetric cut'))
res.append(reml(R, Nlo, 180, 'REML 180-d, symmetric cut'))
Rd, Nd = table('reddened', decor=True), table('control_staticDIB', decor=True, extra=lowamp)
res.append(lin(Rd, Nd, 'decorrelated vs beta,gamma,kappa (sym. cut)'))
res.append(reml(Rd, Nd, 0, 'REML white, decorrelated'))
res.append(reml(Rd, Nd, 180, 'REML 180-d, decorrelated'))
Id = table('control_trend2pct', decor=True, extra=lowamp)
rec = lin(Id, Nd, 'injection 2% after decorrelation (recovered f2)'); res.append(rec)
print('   -> recovered rms %.2f%% of 2%%' % (100 * np.sqrt(max(rec['f2'], 0))))
MG = lambda s: s.grvs_mag + 5 * np.log10(s.parallax / 100) - 0.6 * s.ag.fillna(0)
mcut = np.nanmedian(MG(df[df.grp == 'reddened']))
res.append(lin(table('reddened', extra=lambda s: MG(s) < mcut), Nlo, f'luminous reddened (M<{mcut:.1f}) vs symmetric null'))
res.append(lin(table('reddened', extra=lambda s: MG(s) >= mcut), Nlo, f'less luminous reddened vs symmetric null'))
res.append(reml(table('reddened', extra=lambda s: MG(s) < mcut), Nlo, 0, 'REML white, luminous half'))
res.append(reml(table('reddened', extra=lambda s: MG(s) >= mcut), Nlo, 0, 'REML white, less luminous half'))
if len(red_sb1):
    hi = lambda s: s.rv_amplitude_robust > 40
    Rb, Nb = table('reddened_SB1'), table('control_staticDIB', extra=hi)
    res.append(lin(Rb, Nb, 'INDEPENDENT: rv_amp>40 reddened vs rv_amp>40 null'))
    Rb2, Nb2 = table('reddened_SB1', decor=True), table('control_staticDIB', decor=True, extra=hi)
    res.append(lin(Rb2, Nb2, 'INDEPENDENT, decorrelated'))
    Rall = pd.concat([Rd, Rb2]); Nall = pd.concat([Nd, Nb2])
    res.append(lin(Rall, Nall, 'COMBINED (all reddened, decorrelated)'))
pd.DataFrame(res).to_csv(pre + '_robustness2.csv', index=False)
