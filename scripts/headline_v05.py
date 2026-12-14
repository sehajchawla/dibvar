"""v0.5 headline, incidence and per-cell limits (review round 3).
Changes from headline_v04.py:
 * Conservative noise scale: k_cons = min(k_null, 1) per Teff bin, so the per-epoch errors are never inflated
   beyond the control-window calibration (k_null > 1 comes from the static-band degeneracy in the null).
 * Stars whose fitted band is implausibly strong for their reddening are excluded: EW/E(BP-RP) > 300 mA/mag or
   EW > 2.5 x the DR4 map EW at the star's distance (likely blends with stellar features).
 * Upper limits by Neyman construction (simulated coverage), not the bootstrap percentile.
 * Raw (unsubtracted) significance reported; incidence also without bias subtraction; coverage at several Delta.
Usage: python3 scripts/headline_v05.py data/work/lk3 -> results/checks/headline_v05.txt, incidence_v05.csv,
       results/per_star_v05.csv"""
import sys, numpy as np, pandas as pd
src = open('scripts/headline_v04.py').read().split("a, V0 = limit(R, gabs)")[0]
pre = sys.argv[1]; sys.argv = [sys.argv[0], pre, '1000']; exec(src)
out = []
def say(s): print(s, flush=True); out.append(s)
rng = np.random.default_rng(11)
st = df[df.grp == 'reddened'].drop_duplicates('source_id').set_index('source_id')
knull = df[df.grp == 'control_staticDIB'].groupby('teff_bin').kraw.median()
tbin = df.drop_duplicates('source_id').set_index('source_id').teff_bin

def coeff_k(sid, ser, EW, k):
    ref = S[(sid, 'reddened')]['A']; idx = {t: j for j, t in enumerate(ref['t'])}
    m = np.array([t in idx for t in ser['t']]); j = np.array([idx[t] for t in ser['t'][m]])
    sA = dict(t=ser['t'][m], d=ser['d'][m], e=ser['e'][m], C=ref['C'][:, j], Ce=ref['Ce'][:, j])
    t, d, sig, lam = prepare(sA, EW, k)
    a, cov = trend_coeffs(t, d, sig, 1); return a[0], cov[0, 0]
R['k_null'] = [Kk[(s, 'reddened')] for s in R.source_id]
R['k_cons'] = np.minimum(R.k_null, 1.0)
R['c_cons'] = [coeff_k(s, I[(s, 'red', 0.0)], e, k)[1] for s, e, k in zip(R.source_id, R.EW0, R.k_cons)]
R['a_cons'] = [coeff_k(s, I[(s, 'red', 0.0)], e, k)[0] for s, e, k in zip(R.source_id, R.EW0, R.k_cons)]
R['c_k1'] = [coeff_k(s, I[(s, 'red', 0.0)], e, 1.0)[1] for s, e in zip(R.source_id, R.EW0)]
R['a_k1'] = [coeff_k(s, I[(s, 'red', 0.0)], e, 1.0)[0] for s, e in zip(R.source_id, R.EW0)]
# map EW and anomaly flag
v = pd.read_csv('data/ism_voxels.csv'); v = v[(v.flags8621 <= 3) & np.isfinite(v.ew8621int)]
mp = []
for sid in R.source_id:
    hp = int(sid // 2**35 // 4**6); d = 1 / st.parallax[sid]; q = v[v.healpix == hp].sort_values('dc')
    mp.append(1e4 * np.interp(d, q.dc.values, q.ew8621int.values) if len(q) >= 2 and np.isfinite(d) and 0 < d <= q.dc.max() + 0.5 else np.nan)
R['EW_map'] = mp; R['ebprp'] = st.ebpminrp.reindex(R.source_id).values; R['mu_fit'] = st.mu_fit.reindex(R.source_id).values
R['anom'] = (R.EWt / R.ebprp > 300) | (R.EWt / R.EW_map > 2.5)
say(f"anomalous-EW stars excluded: {R.anom.sum()} -> {list(R.source_id[R.anom])}")
F = R[~R.anom].reset_index(drop=True)
rec2 = {f: rec[f][~R.anom.values] for f in rec}
Kf = np.sum(rec2[0.02] * F.EW0**2 / F.c) / np.sum(F.EW0**2 / F.c)
say(f"final sample N={len(F)}; information-weighted recovery at 2%: {Kf:.3f} (capped at 1 for the limits)"); Kf = min(Kf, 1.0)

def neyman(a, V0, s=None, n=500, q=0.05):
    s = np.ones_like(a) if s is None else s
    vhat = mle(a, V0, s)[0]
    z = rng.standard_normal((n, len(a)))
    def P(V):
        sim = z * np.sqrt(np.clip(V0 + s * V, 1e-12, None)); return np.mean(mle(sim, np.tile(V0, (n, 1)), np.tile(s, (n, 1))) <= vhat)
    lo, hi = max(vhat, 0.0), 1e-2
    while P(hi) > q: hi *= 2
    for _ in range(30):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if P(mid) > q else (lo, mid)
    return vhat, hi
def boot_sd(a, V0, s=None, nb=1000):
    s = np.ones_like(a) if s is None else s; k = rng.integers(0, len(a), (nb, len(a)))
    return np.std(mle(a[k], V0[k], s[k]))
pct = lambda V: 100 * np.sqrt(max(V, 0) / 3)
res = {}
for lab, acol, ccol in [('k_cons', 'a_cons', 'c_cons'), ('k=1', 'a_k1', 'c_k1'), ('k_null', 'a', 'c')]:
    for samp, T, K in [('final', F, Kf), ('all 255', R, Kpop)]:
        a = T[acol].values / T.EWt.values; V0 = T[ccol].values / T.EWt.values**2
        vh, ul = neyman(a, V0); sd = boot_sd(a, V0)
        res[(lab, samp)] = pct(ul) / K
        say(f"no subtraction, {lab:7s}, {samp:8s}: f_hat={pct(vh):.2f}%  V_hat={vh:.2e} ({vh/sd:.1f} sigma raw)  Neyman 95% UL {pct(ul)/K:.2f}%")
# null-subtracted variants on the final sample (null-calibrated k; bias uncertainty via bootstrap of the nulls)
inn = rng.integers(0, len(ids), (300, len(ids))); gbs = np.array([mle(NA[:, k], NC[:, k]) for k in inn])
for lab, fn in [('additive', lambda g: bias_at(F.EW0.values, g)), ('fractional (310 null)', lambda g: g[2] / NE[2]**2 * F.EW0.values**2)]:
    a = F.a.values / F.EWt.values
    vh, ul = neyman(a, (F.c.values + fn(gabs)) / F.EWt.values**2)
    uls = [neyman(a, (F.c.values + fn(g)) / F.EWt.values**2, n=200)[1] for g in gbs[:40]]
    say(f"null-subtracted ({lab}): f_hat={'-' if vh<0 else ''}{pct(abs(vh)):.2f}%  Neyman UL {pct(ul)/Kf:.2f}% (bias-resampled 84th pct {pct(np.percentile(uls, 84))/Kf:.2f}%)")
w = (F.EWt**2 / F.c_cons)**2; say(f"N_eff={w.sum()**2/(w**2).sum():.1f}; top-10 share {np.sort(w)[::-1][:10].sum()/w.sum():.2f}")
say(f"step limit (efficiency sqrt3/2): {res[('k_cons','final')]/(np.sqrt(3)/2):.2f}%")
# coverage of the Neyman limit (no-subtraction model) at a few true values
a0 = F.a_cons.values / F.EWt.values; V00 = F.c_cons.values / F.EWt.values**2
for ft in [0.005, 0.01]:
    Vt = 3 * ft**2; hits = 0
    for _ in range(150):
        sim = rng.standard_normal(len(a0)) * np.sqrt(V00 + Vt); hits += neyman(sim, V00, n=400)[1] >= Vt
    say(f"Neyman coverage at f={100*ft:.1f}%: {hits/150:.2f} (150 sims)")

P = np.linspace(0, 1, 4001)
def post_ul(a, V0, m, q=0.95):
    l0 = -0.5 * a**2 / V0; l1 = np.logaddexp(-0.5 * (a - m)**2 / V0, -0.5 * (a + m)**2 / V0) - np.log(2)
    with np.errstate(divide='ignore'):
        L = np.logaddexp(np.log1p(-P)[:, None], np.log(P)[:, None] + (l1 - l0)[None, :]).sum(1)
    w = np.exp(L - L.max()); cdf = np.cumsum(w) / w.sum()
    return P[np.searchsorted(cdf, q)], P[np.argmax(L)]
# incidence: fixed-amplitude mixture, Bayesian flat prior; b = 0 (k_cons) and b = additive (k_null)
cd = pd.read_csv(pre + '_clouddist.csv'); cd = cd[cd.ok].set_index('source_id')
def Kst(De, sel):
    fs = np.array(sorted(rec2)); fv = De / np.sqrt(12); M = np.array([rec2[x][sel] for x in fs]).T
    return np.clip(np.array([np.interp(fv, fs, row) for row in M]), 0, 1.5)
rows = []
for model in ['whole sightline', 'dominant cell']:
    sel = np.ones(len(F), bool) if model == 'whole sightline' else F.source_id.isin(cd.index).values
    T = F[sel]; s = np.ones(len(T)) if model == 'whole sightline' else cd.f_dom.reindex(T.source_id).values
    for bias in ['none', 'additive']:
        if bias == 'none': a_ = T.a_cons.values / T.EWt.values; V_ = T.c_cons.values / T.EWt.values**2
        else: a_ = T.a.values / T.EWt.values; V_ = (T.c.values + bias_at(T.EW0.values, gabs)) / T.EWt.values**2
        for De in [0.10, 0.20, 0.35, 0.50, 0.70, 1.00]:
            m = np.sqrt(3) * De / np.sqrt(12) * Kst(De, sel) * s * T.EW0.values / T.EWt.values
            ul, ph = post_ul(a_, V_, m)
            rows.append(dict(model=model, bias=bias, end_to_end=De, n=len(T), p_map=ph, p_ul95=ul))
            say(f"incidence {model:15s} bias={bias:8s} >= {100*De:3.0f}%: p < {ul:.3f} (MAP {ph:.3f})")
pd.DataFrame(rows).to_csv('results/checks/incidence_v05.csv', index=False)
for De in [0.10, 0.20, 0.35, 1.00]:
    a_ = F.a_cons.values / F.EWt.values; V_ = F.c_cons.values / F.EWt.values**2
    m = np.sqrt(3) * De / np.sqrt(12) * Kst(De, np.ones(len(F), bool)) * F.EW0.values / F.EWt.values
    cov = []
    for pt in [0.0, 0.03]:
        h = 0
        for _ in range(200):
            var = rng.random(len(F)) < pt; asim = rng.normal(0, np.sqrt(V_)) + var * rng.choice([-1, 1], len(F)) * m
            h += post_ul(asim, V_, m)[0] >= pt
        cov.append(h / 200)
    say(f"incidence coverage (b=0) at Delta={100*De:.0f}%: p_true=0 -> {cov[0]:.2f}, p_true=0.03 -> {cov[1]:.2f}")

# per-cell limits, no subtraction, k_cons, Neyman
for tag, cdf in [('flags<=3', pre + '_clouddist.csv'), ('flags<=1', pre.replace('lk3', 'lk3f1') + '_clouddist.csv')]:
    c2 = pd.read_csv(cdf); c2 = c2[c2.ok].set_index('source_id'); T = F[F.source_id.isin(c2.index)]
    a_ = T.a_cons.values / T.EWt.values; V_ = T.c_cons.values / T.EWt.values**2
    for lab, s in [('dominant cell', c2.f_dom.reindex(T.source_id).values**2), ('independent cells', c2.H.reindex(T.source_id).values)]:
        vh, ul = neyman(a_, V_, s); say(f"cells {tag} N={len(T)} {lab}: rms < {pct(ul)/Kf:.2f}%")
# per-star table
sw = pd.read_csv(pre + '_sweep_dr4.csv').set_index('source_id'); swd = pd.read_csv(pre.replace('lk3', 'lk3dom') + '_sweep_dr4.csv').set_index('source_id')
w = (R.EWt**2 / R.c_cons)**2
PS = pd.DataFrame(dict(source_id=R.source_id, G_RVS=st.grvs_mag.reindex(R.source_id).round(2).values, teff_K=st.teff.reindex(R.source_id).round(-2).values,
    ebprp=R.ebprp.round(2), EW_mA=R.EWt.round(0), EW_map_mA=R.EW_map.round(0), centre_nm=R.mu_fit.round(3), n_ep=st.n.reindex(R.source_id).values,
    change_e2e_pct=(200 * R.a_cons / R.EWt / Kf).round(2), err_e2e_pct=(200 * np.sqrt(R.c_cons) / R.EWt / Kf).round(2),
    info_frac=(w / w[~R.anom].sum()).where(~R.anom).round(4), excluded_anomalous_EW=R.anom,
    D50_pc=cd.D50_pc.reindex(R.source_id).round(0).values, f_dom=cd.f_dom.reindex(R.source_id).round(3).values,
    sweep_D50_au=sw.sweep_AU.reindex(R.source_id).round(1).values, sweep_Ddom_au=swd.sweep_AU.reindex(R.source_id).round(1).values))
PS.sort_values('info_frac', ascending=False).to_csv('results/per_star_v05.csv', index=False)
fin = PS[~PS.excluded_anomalous_EW]
say(f"sweep at D50 (final): median {fin.sweep_D50_au.median():.1f}, 10-90% {fin.sweep_D50_au.quantile(.1):.1f}-{fin.sweep_D50_au.quantile(.9):.1f} au; "
    f"at D_dom: median {fin.sweep_Ddom_au.median():.1f}, 10-90% {fin.sweep_Ddom_au.quantile(.1):.1f}-{fin.sweep_Ddom_au.quantile(.9):.1f} au")
say(f"median EW (final) {fin.EW_mA.median():.0f}; median end-to-end error {fin.err_e2e_pct.median():.1f}%; f_dom median {fin.f_dom.median():.2f}")
open('results/checks/headline_v05.txt', 'w').write('\n'.join(out) + '\n')
