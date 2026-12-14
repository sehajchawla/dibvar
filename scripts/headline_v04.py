"""v0.4 headline limit and incidence limits.
Changes from v0.3 (referee round 2):
 * Null bias modelled as a function of band strength. Static nulls at EW 100-450 mA show that the excess trend
   variance of a constant band is roughly constant in mA^2 (additive), not in fractional units. For each
   reddened star the bias is interpolated (log-log in EW) from the four nulls.
 * Fractional changes are taken relative to the band EW corrected for the stellar contribution that the template
   fit absorbs (measured EW minus inserted EW in the nulls, ~22 mA, per Teff bin).
 * Recovery from real-band injections into the reddened stars themselves (scripts/injection_v04.py), per star and
   amplitude, including clipping losses.
 * Incidence: fixed-amplitude model (a varying sightline changes linearly by Delta end to end, random sign),
   Bayesian 95% upper limit on p with a flat prior; frequentist coverage checked by simulation.
Usage: python3 scripts/headline_v04.py data/work/lk3 [nboot] -> results/checks/headline_v04.txt, incidence_v04.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.constraint import load, linear_coeffs
from dibvar.likelihood import prepare, trend_coeffs
pre = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rng = np.random.default_rng(7); out = []
def say(s): print(s, flush=True); out.append(s)
df, S = load(pre); I = np.load(pre + '_inj_v04.npy', allow_pickle=True).item()
Kk = df.set_index(['source_id', 'grp']).k; teff = df.drop_duplicates('source_id').set_index('source_id').teff
EDGES = [1e4, 1.3e4, 1.5e4, 1.75e4, 2e4, 2.5e4, 6e4]; EWS = [100.0, 200.0, 310.0, 450.0]

def coeff(sid, grp_ref, ser, EW):
    ref = S[(sid, grp_ref)]['A']; idx = {t: j for j, t in enumerate(ref['t'])}
    m = np.array([t in idx for t in ser['t']]); j = np.array([idx[t] for t in ser['t'][m]])
    sA = dict(t=ser['t'][m], d=ser['d'][m], e=ser['e'][m], C=ref['C'][:, j], Ce=ref['Ce'][:, j])
    t, d, sig, lam = prepare(sA, EW, Kk[(sid, grp_ref)])
    if len(d) < 12: return np.nan, np.nan
    a, cov = trend_coeffs(t, d, sig, 1)          # absolute units (mA)
    return a[0], cov[0, 0]

def mle(a, V0, s=None, lo=None):
    """MLE of G for a_i ~ N(0, V0_i + s_i G) by bisection on the score; vectorised over rows (bootstraps)."""
    a, V0 = np.atleast_2d(a), np.atleast_2d(V0); s = np.ones_like(V0) if s is None else np.atleast_2d(s) * np.ones_like(V0)
    lo = -np.min(V0 / s, 1) * 0.999; hi = 10 * np.max(a**2 / s, 1) + np.max(V0 / s, 1)
    score = lambda G: np.sum((a**2 - (V0 + s * G[:, None])) * s / (V0 + s * G[:, None])**2, 1)
    for _ in range(80):
        mid = 0.5 * (lo + hi); sc = score(mid); lo = np.where(sc > 0, mid, lo); hi = np.where(sc > 0, hi, mid)
    return 0.5 * (lo + hi)

# ---- nulls at four band strengths, absolute units
off = {}; NUL = {}
for ew in EWS:
    rr = []
    for (sid, kind, p), ser in I.items():
        if kind == 'null' and p == ew:
            a, c = coeff(sid, 'control_staticDIB', ser, ser['EW0']); rr.append((sid, a, c, ser['EW0']))
    T = pd.DataFrame(rr, columns=['source_id', 'a', 'c', 'EW0']).dropna().sort_values('source_id')
    NUL[ew] = T
    if ew == 200.0:
        T['tb'] = pd.cut(teff.reindex(T.source_id).values, EDGES).astype(str)
        off = (T.EW0 - ew).groupby(T.tb).median().to_dict()
ids = sorted(set.intersection(*[set(NUL[e].source_id) for e in EWS]))
NA = np.array([NUL[e].set_index('source_id').a.reindex(ids).values for e in EWS])     # (4, Nn)
NC = np.array([NUL[e].set_index('source_id').c.reindex(ids).values for e in EWS])
NE = np.array([NUL[e].set_index('source_id').EW0.reindex(ids).median() for e in EWS])  # measured EW of each null
gabs = mle(NA, NC)
say(f"null bias (abs, mA^2) at measured EW {NE.round(0).tolist()}: {gabs.round(1).tolist()}  (N={len(ids)})")
say(f"stellar EW offset per Teff bin (mA): { {k: round(v, 1) for k, v in off.items()} }")

# ---- reddened stars, absolute coefficients from the un-injected rerun
rows = []
for (sid, kind, p), ser in I.items():
    if kind == 'red' and p == 0.0:
        a, c = coeff(sid, 'reddened', ser, ser['EW0'])
        tb = str(pd.cut([teff[sid]], EDGES).astype(str)[0])
        rows.append((sid, a, c, ser['EW0'], off.get(tb, np.median(list(off.values())))))
R = pd.DataFrame(rows, columns=['source_id', 'a', 'c', 'EW0', 'off']).dropna().sort_values('source_id').reset_index(drop=True)
R['EWt'] = R.EW0 - R.off
# per-star recovery from the real-band injections (absolute units, relative to the injected change)
rec = {}
for f in [0.02, 0.05, 0.10, 0.20, 0.30]:
    v = []
    for r in R.itertuples():
        a1, _ = coeff(r.source_id, 'reddened', I[(r.source_id, 'red', f)], r.EW0)
        v.append((a1 - r.a) / (np.sqrt(3) * f * r.EW0))    # injected change is f of the fitted (measured) band
    v = np.array(v); rec[f] = np.where(np.isfinite(v), v, np.nanmedian(v))
Kpop = np.sum(rec[0.02] / R.c * R.EW0**2) / np.sum(R.EW0**2 / R.c)
say(f"real-band recovery (information-weighted): " + ", ".join(f"{100*f:.0f}%: {np.sum(rec[f]*R.EW0**2/R.c)/np.sum(R.EW0**2/R.c):.3f}" for f in rec))

def bias_at(EW, g):   # log-log interpolation of null bias (abs) vs measured EW, then constant outside
    return np.exp(np.interp(np.log(EW), np.log(NE), np.log(np.clip(g, 1e-3, None))))

def limit(R, g_null, fracnorm='true'):
    EWn = R.EWt.values if fracnorm == 'true' else R.EW0.values
    a = R.a.values / EWn; V0 = (R.c.values + bias_at(R.EW0.values, g_null)) / EWn**2
    return a, V0

a, V0 = limit(R, gabs); G = mle(a, V0)[0]
# bootstrap: resample reddened and null stars
ir = rng.integers(0, len(R), (NB, len(R))); inn = rng.integers(0, len(ids), (NB, len(ids)))
gb = np.array([mle(NA[:, k], NC[:, k]) for k in inn])                     # (NB, 4)
GB = np.empty(NB)
for b in range(NB):
    ab, Vb = limit(R.iloc[ir[b]], gb[b]); GB[b] = mle(ab, Vb)[0]
ul = np.percentile(GB, 95); Kc = Kpop
f = lambda G: 100 * np.sqrt(max(G, 0) / 3)
say(f"N_red={len(R)}  G_hat={G:.2e} +- {GB.std():.2e} ({G/GB.std():.2f} sigma)")
say(f"f_slow 95% UL: {f(ul):.2f}% (not recovery-corrected), {f(ul)/Kc:.2f}% after recovery {Kc:.3f}")
# conservative: no null subtraction at all (any pipeline bias only adds variance)
GBn = np.array([mle(R.a.values[ir[b]] / R.EWt.values[ir[b]], R.c.values[ir[b]] / R.EWt.values[ir[b]]**2)[0] for b in range(NB)])
say(f"CONSERVATIVE (no null subtraction): f_slow 95% UL {f(np.percentile(GBn, 95))/Kc:.2f}% (raw {f(np.percentile(GBn, 95)):.2f}%)")
np.save('results/checks/headline_v04_boot_nosub.npy', GBn)
# variants
for lab, kw in [('fractions relative to measured EW (v0.3 normalisation)', dict(fracnorm='measured'))]:
    GBv = np.array([mle(*limit(R.iloc[ir[b]], gb[b], **kw))[0] for b in range(NB)])
    say(f"variant: {lab}: {f(np.percentile(GBv, 95))/Kc:.2f}%")
GB310 = np.array([mle(R.a.values[ir[b]] / R.EWt.values[ir[b]], (R.c.values[ir[b]] / R.EWt.values[ir[b]]**2 + gb[b][2] / NE[2]**2))[0] for b in range(NB)])
say(f"variant: single 310-mA null in fractional units (v0.3 bias model), true-EW normalisation: {f(np.percentile(GB310,95))/Kc:.2f}%")
# MLE of reddened and null separately (for the text)
Gr_raw = mle(R.a.values / R.EWt.values, R.c.values / R.EWt.values**2)[0]
say(f"reddened-only MLE (no bias subtraction): f={f(Gr_raw):.2f}%  G={Gr_raw:.2e}; null bias at median reddened EW "
    f"{np.median(R.EW0):.0f} mA: G={bias_at(np.median(R.EW0), gabs)/np.median(R.EWt)**2:.2e}")
w = (R.EWt**2 / (R.c + bias_at(R.EW0.values, gabs)))**2; say(f"effective number of stars (Fisher weights) N_eff={w.sum()**2/(w**2).sum():.1f}; 10 stars carry {np.sort(w)[::-1][:10].sum()/w.sum():.2f}")
np.save('results/checks/headline_v04_boot.npy', GB)

# ---- incidence: fixed-amplitude mixture, Bayesian flat prior on p
cd = pd.read_csv(pre + '_clouddist.csv'); cd = cd[cd.ok].set_index('source_id')
P = np.linspace(0, 1, 4001)
def post_ul(a, V0, m, q=0.95):
    l0 = -0.5 * a**2 / V0; l1 = np.logaddexp(-0.5 * (a - m)**2 / V0, -0.5 * (a + m)**2 / V0) - np.log(2)
    with np.errstate(divide='ignore'):
        L = np.logaddexp(np.log1p(-P)[:, None], np.log(P)[:, None] + (l1 - l0)[None, :]).sum(1)
    w = np.exp(L - L.max()); cdf = np.cumsum(w) / w.sum()
    return P[np.searchsorted(cdf, q)], P[np.argmax(L)]
def Kstar(De):     # per-star recovery at end-to-end change De (rms f = De/sqrt12), interpolated over amplitudes
    fs = np.array(sorted(rec)); fv = De / np.sqrt(12)
    M = np.array([rec[x] for x in fs]).T
    return np.clip(np.array([np.interp(fv, fs, row) for row in M]), 0, 1.5)
rows = []
DES = [0.10, 0.20, 0.35, 0.50, 0.70, 1.00]
for model in ['whole sightline', 'dominant cell']:
    sel = np.ones(len(R), bool) if model == 'whole sightline' else R.source_id.isin(cd.index).values
    T = R[sel]; a_, V_ = limit(T, gabs)
    s = np.ones(len(T)) if model == 'whole sightline' else cd.f_dom.reindex(T.source_id).values
    for De in DES:
        Ks = Kstar(De)[sel]
        m = np.sqrt(3) * (De / np.sqrt(12)) * Ks * s * T.EW0.values / T.EWt.values   # trend coefficient of the change
        ul, ph = post_ul(a_, V_, m)
        # same on the static null (310 mA), as a check
        an = NA[2] / NE[2]; Vn = (NC[2] + gabs[2]) / NE[2]**2
        mn = np.sqrt(3) * De / np.sqrt(12) * np.median(Ks) * (rng.choice(s, len(an)) if model != 'whole sightline' else 1)
        uln, phn = post_ul(an, Vn, mn)
        rows.append(dict(model=model, end_to_end=De, n=len(T), p_map=ph, p_ul95=ul, null_p_map=phn, null_p_ul95=uln))
        say(f"incidence {model:16s} change >= {100*De:3.0f}% end to end: p < {ul:.3f} (MAP {ph:.3f}); null: p < {uln:.3f} (MAP {phn:.3f})")
pd.DataFrame(rows).to_csv('results/checks/incidence_v04.csv', index=False)
# coverage of the Bayesian limit (whole sightline, De = 35%): simulate a from the model with p_true
cov = []
a_, V_ = limit(R, gabs); m = np.sqrt(3) * (0.35 / np.sqrt(12)) * Kstar(0.35) * R.EW0.values / R.EWt.values
for pt in [0.0, 0.02, 0.05]:
    hits = 0
    for _ in range(300):
        var = rng.random(len(R)) < pt; sg = rng.choice([-1, 1], len(R))
        asim = rng.normal(0, np.sqrt(V_)) + var * sg * m
        hits += post_ul(asim, V_, m)[0] >= pt
    cov.append(hits / 300); say(f"coverage check (35%, p_true={pt}): {hits/300:.3f}")
open('results/checks/headline_v04.txt', 'w').write('\n'.join(out) + '\n')
