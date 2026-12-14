"""Analyse the v0.4 injection runs (scripts/injection_v04.py).
(1) Recovery of real-band trends in the reddened stars, per amplitude, incl. clipping losses.
(2) Static-null bias versus synthetic band strength: is it fractional or additive?
(3) Headline limit with an EW-dependent null bias.
Usage: python3 scripts/analyse_v04.py data/work/lk3 -> results/checks/injection_v04_*.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs, mle, loglike
from dibvar.likelihood import prepare, trend_coeffs
pre = sys.argv[1]
df, S = load(pre); I = np.load(pre + '_inj_v04.npy', allow_pickle=True).item()
K = df.set_index(['source_id', 'grp']).k
def coeff(sid, grp_ref, ser, EW=None):
    ref = S[(sid, grp_ref)]['A']; idx = {t: j for j, t in enumerate(ref['t'])}
    m = np.array([t in idx for t in ser['t']]); j = np.array([idx[t] for t in ser['t'][m]])
    sA = dict(t=ser['t'][m], d=ser['d'][m], e=ser['e'][m], C=ref['C'][:, j], Ce=ref['Ce'][:, j])
    EW = ser['EW0'] if EW is None else EW
    t, d, sig, lam = prepare(sA, EW, K[(sid, grp_ref)])
    if len(d) < 12: return np.nan, np.nan, np.nan
    a, cov = trend_coeffs(t, d / EW, sig / EW, 1)
    return a[0], cov[0, 0], 1 - len(d) / m.sum()
G = np.linspace(-0.0045, 0.4, 40001)
# (1) recovery in reddened stars
rows = []
for (sid, kind, p), ser in I.items():
    if kind != 'red': continue
    EW0 = I[(sid, 'red', 0.0)]['EW0']               # normalise every amplitude by the un-injected EW
    a, c, fclip = coeff(sid, 'reddened', ser, EW0)
    rows.append((sid, p, a, c, fclip, EW0))
R = pd.DataFrame(rows, columns=['source_id', 'f', 'a', 'c', 'fclip', 'EW0'])
base = R[R.f == 0].set_index('source_id')
lk3 = linear_coeffs(df, S, 'reddened').set_index('source_id')
j = base.index.intersection(lk3.index)
print(f"(1) un-injected rerun vs lk3: N={len(j)}, median |da|/sqrt(c) = {np.median(np.abs(base.a[j]-lk3.a[j])/np.sqrt(lk3.c[j])):.3f}")
N0 = linear_coeffs(df, S, 'control_staticDIB'); b = mle(N0.a.values, N0.c.values, np.ones(len(N0)), G)
out1 = []
for f, T in R.groupby('f'):
    if f == 0: continue
    T = T.set_index('source_id'); da = T.a - base.a.reindex(T.index); w = 1 / base.c.reindex(T.index)
    ok = np.isfinite(da) & np.isfinite(w)
    rec = np.sum(w[ok] * da[ok]) / np.sum(w[ok]) / (np.sqrt(3) * f)
    # population recovery: G(injected) - G(un-injected), same stars
    g1 = mle(T.a[ok].values, T.c[ok].values, np.ones(ok.sum()), G); g0 = mle(base.a.reindex(T.index)[ok].values, base.c.reindex(T.index)[ok].values, np.ones(ok.sum()), G)
    out1.append(dict(f_inj=f, recovery_trend=rec, recovery_q16=np.percentile(da[ok] / (np.sqrt(3) * f), 16), recovery_q50=np.median(da[ok] / (np.sqrt(3) * f)),
                     recovery_q84=np.percentile(da[ok] / (np.sqrt(3) * f), 84), f_pop_recovered=np.sqrt(max(g1 - g0, 0) / 3),
                     clipped_epochs_mean=T.fclip.mean(), clipped_epochs_max=T.fclip.max(), n=ok.sum()))
o1 = pd.DataFrame(out1); print(o1.round(4).to_string()); o1.to_csv('results/checks/injection_v04_recovery.csv', index=False)
pd.DataFrame({'source_id': R.source_id, 'f': R.f, 'a': R.a, 'c': R.c, 'fclip': R.fclip}).to_csv('results/checks/injection_v04_perstar.csv', index=False)
# (2) null bias vs band strength
out2 = []
for ew in [100.0, 200.0, 310.0, 450.0]:
    rr = [(sid,) + coeff(sid, 'control_staticDIB', ser) + (ser['EW0'],) for (sid, kind, p), ser in I.items() if kind == 'null' and p == ew]
    T = pd.DataFrame(rr, columns=['source_id', 'a', 'c', 'fclip', 'EW0']).dropna()
    T = T.merge(df[df.grp == 'control_staticDIB'][['source_id', 'rv_amplitude_robust']], on='source_id')
    for lab, U in [('all', T), ('rvamp<=40', T[T.rv_amplitude_robust <= 40])]:
        gb = mle(U.a.values, U.c.values, np.ones(len(U)), G)
        bs = []
        rng = np.random.default_rng(2)
        for _ in range(300):
            k = rng.integers(0, len(U), len(U)); bs.append(mle(U.a.values[k], U.c.values[k], np.ones(len(U)), G))
        out2.append(dict(EW_inj=ew, sample=lab, n=len(U), EW0_med=U.EW0.median(), G_null=gb, G_null_err=np.std(bs),
                         frms_null_pct=100 * np.sqrt(max(gb, 0) / 3), G_abs_mA2=gb * U.EW0.median() ** 2))
o2 = pd.DataFrame(out2); print(o2.round(6).to_string()); o2.to_csv('results/checks/injection_v04_nullbias.csv', index=False)
