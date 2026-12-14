"""Is the epoch-to-epoch (white) excess interstellar or a noise-calibration floor?
Fit per-epoch excess variance in absolute units (mÅ^2), V_ex = A + B * EW^2, against the static null:
interstellar fractional variability predicts B > 0 (scales with EW^2); an additive calibration floor predicts A > 0, B ~ 0.
Also splits by EW tercile and G_RVS. Usage: python3 scripts/white_diag.py data/work/lk4"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.argv += [] 
from dibvar.constraint import load
from dibvar.likelihood import star_lambda
pre = sys.argv[1]; df, S = load(pre); rng = np.random.default_rng(4)
def resid(sid, grp, k, decor=True):
    s = S[(sid, grp)]['A']; lam = star_lambda(s['C'], s['Ce'])
    d, sig = s['d'].astype(float), k * lam * s['e']; X = np.c_[s['beta'], s['gam'], s['kap']]
    ok = np.isfinite(d) & (sig > 0) & np.isfinite(X).all(1); d, sig, X = d[ok], sig[ok], X[ok]
    m = np.abs((d - np.median(d)) / sig) < 5; d, sig, X = d[m], sig[m], X[m]
    A = np.c_[np.ones(len(d)), (X - X.mean(0)) / (X.std(0) + 1e-12)] if decor else np.ones((len(d), 1))
    W = 1 / sig**2; c = np.linalg.lstsq(A * np.sqrt(W)[:, None], d * np.sqrt(W), rcond=None)[0]
    r = d - A @ c
    return r, sig, len(d) - A.shape[1]
def excess(grp, extra=None):
    sub = df[df.grp == grp]
    if grp == 'reddened': sub = sub[(sub.EW0_mA > 30) & (sub.EW2_mA > 30)]
    if extra is not None: sub = sub[extra(sub)]
    out = []
    for r in sub.itertuples():
        res, sig, dof = resid(r.source_id, grp, r.k)
        if dof < 10: continue
        # moment estimator of per-epoch excess variance (mÅ^2) and its error
        v = (np.sum(res**2) - np.sum(sig**2) * dof / len(res)) / dof
        ev = np.sqrt(2 / dof) * np.mean(sig**2)
        out.append((r.source_id, r.EW0_mA, r.grvs_mag, v, ev, np.median(sig)))
    return pd.DataFrame(out, columns=['source_id', 'EW', 'G', 'v', 'ev', 'sig'])
R = excess('reddened'); N = excess('control_staticDIB', extra=lambda s: s.rv_amplitude_robust <= 40)
EWn = 0.065 * 0.19 * np.sqrt(2 * np.pi) * 1e4   # injected static band EW in mÅ
N['EW'] = EWn
print(f"static-null band EW = {EWn:.0f} mÅ;  median per-epoch sigma: red {R.sig.median():.1f}, null {N.sig.median():.1f} mÅ")
# weighted fit V = A + B EW^2 on reddened minus null mean (null provides the calibration floor at its EW)
def fitAB(T):
    w = 1 / T.ev.values**2; X = np.c_[np.ones(len(T)), (T.EW.values / 250)**2]
    c = np.linalg.lstsq(X * np.sqrt(w)[:, None], T.v.values * np.sqrt(w), rcond=None)[0]; return c
nullfloor = np.average(N.v, weights=1 / N.ev**2)
boots = []
for _ in range(1000):
    Rb = R.iloc[rng.integers(0, len(R), len(R))]; Nb = N.iloc[rng.integers(0, len(N), len(N))]
    Rb = Rb.assign(v=Rb.v - np.average(Nb.v, weights=1 / Nb.ev**2)); boots.append(fitAB(Rb))
boots = np.array(boots); c = fitAB(R.assign(v=R.v - nullfloor))
print(f"V_excess(mÅ^2) = A + B (EW/250mÅ)^2:  A = {c[0]:.1f} ± {boots[:,0].std():.1f},  B = {c[1]:.1f} ± {boots[:,1].std():.1f}")
print(f"  -> B 95% UL: white fractional rms at any EW < {100*np.sqrt(max(np.percentile(boots[:,1],95),0))/250:.2f}% ")
for lab, m in zip(['low EW', 'mid EW', 'high EW'], np.array_split(np.argsort(R.EW.values), 3)):
    T = R.iloc[m]; ex = np.average(T.v, weights=1 / T.ev**2) - nullfloor
    print(f"  {lab}: EW median {T.EW.median():.0f} mÅ, G_RVS median {T.G.median():.1f}, excess {ex:+.1f} mÅ^2 "
          f"-> {100*np.sqrt(max(ex,0))/T.EW.median():.1f}% of EW")
# v0.4: three-term fit, V = A + B (EW/250) + C (EW/250)^2 (independent clouds give variance ~ EW, coherent ~ EW^2)
def fitABC(T):
    w = 1 / T.ev.values**2; x = T.EW.values / 250; X = np.c_[np.ones(len(T)), x, x**2]
    return np.linalg.lstsq(X * np.sqrt(w)[:, None], T.v.values * np.sqrt(w), rcond=None)[0]
bb = []
for _ in range(1000):
    Rb = R.iloc[rng.integers(0, len(R), len(R))]; Nb = N.iloc[rng.integers(0, len(N), len(N))]
    bb.append(fitABC(Rb.assign(v=Rb.v - np.average(Nb.v, weights=1 / Nb.ev**2))))
bb = np.array(bb); c3 = fitABC(R.assign(v=R.v - nullfloor))
print(f"V_excess = A + B x + C x^2 (x = EW/250 mA): A = {c3[0]:.1f} ± {bb[:,0].std():.1f}, B = {c3[1]:.1f} ± {bb[:,1].std():.1f}, C = {c3[2]:.1f} ± {bb[:,2].std():.1f} mA^2")
tot = np.average(R.v, weights=1 / R.ev**2) - nullfloor
print(f"total excess {tot:.1f} mA^2 = {100*np.sqrt(tot)/R.EW.median():.1f}% of median EW; red N={len(R)}, null N={len(N)}")
tb = []
for _ in range(1000):
    Rb = R.iloc[rng.integers(0, len(R), len(R))]; Nb = N.iloc[rng.integers(0, len(N), len(N))]
    tb.append(np.average(Rb.v, weights=1 / Rb.ev**2) - np.average(Nb.v, weights=1 / Nb.ev**2))
print(f"total excess significance: {tot:.1f} +- {np.std(tb):.1f} mA^2 ({tot/np.std(tb):.1f} sigma); per cent of 193 mA: {100*np.sqrt(tot)/193:.1f}%")
