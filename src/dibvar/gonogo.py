"""Go/no-go analysis: can the DIB-window excess scatter be modelled away, and what population-level
sensitivity to DIB variability do we reach?

Identical processing for reddened and control stars. Per star and per method we compute
  s_dib : robust scatter of per-epoch dEW in the DIB window (fixed mu, sigma)
  s_ctl : median robust scatter over control windows
Methods:
  A  : differential fit with continuum + stellar shift + global shift + LSF terms   (pilot method)
  B  : A, then per-star linear decorrelation of the window series against instrument covariates
       (FoV, CCD row, number of combined / deblended CCDs, time)
  C  : B, plus the per-epoch common mode of the control windows (median control dEW) as a regressor
Population statistic (per method):
  null calibration  k^2 = median(s_dib^2 / s_ctl^2) over CONTROL stars
  excess variance   X_i = s_dib,i^2 - k^2 s_ctl,i^2        (reddened stars)
  f^2 = mean_i(X_i / EW_i^2)  -> f_rms = sqrt(max(f^2,0)); 95% upper limit via bootstrap over stars
  The same statistic computed on control stars (with a nominal EW) is the null check.
"""
import numpy as np, pandas as pd
from dibvar.fit import WAVE, median_template, fit_absolute, stellar_only, series

MU2, SIG2, HW2 = 864.62, 0.55, 1.6   # broad DIB (Gaia DR4 stacked fits), sigma ~ Lorentzian HWHM
CTRL2 = [852.6, 857.0]
MU, SIG = 862.31, 0.19          # population DIB centre (vacuum, barycentric) and Gaussian sigma, nm
CTRL = [852.2, 853.0, 856.8, 857.6]
STELLAR_WIN = [858.55, 865.45]   # weak stellar features in B stars, away from both DIBs
LAGS = {'lt10d': (0, 10), '10to200d': (10, 200), '200to700d': (200, 700), 'gt700d': (700, 1e5)}


def decode_transit(tid):
    tid = np.asarray(tid, dtype=np.int64)
    return 1 + ((tid >> 15) & 0x03), (tid >> 12) & 0x07


def robust_std(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) > 3 else np.nan


def decorrelate(y, X):
    """Least-squares removal of covariates X (n x k, without constant) from y; returns residuals."""
    A = np.c_[np.ones(len(y)), X]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ coef + coef[0]


def covariates(eps, t):
    fov, row = decode_transit([e['transit_id'] for e in eps])
    nccd = np.array([e['nccd'] for e in eps], float); deb = np.array([e['deb'] for e in eps], float)
    cols = [(fov == 2).astype(float)]
    for r in (5, 6, 7):
        cols.append((row == r).astype(float))
    cols += [nccd - nccd.mean(), deb - deb.mean(), (t - t.mean()) / 1000.0]
    X = np.vstack(cols).T
    X = X[:, X.std(0) > 0]          # drop constant columns
    return X


def depth_scale(eps, T, excl=(860.9, 865.6), lo=847.0, hi=869.5):
    """Per-epoch fractional scaling 'a' of all absorption depths: F = (c0 + c1 x) * (1 + (1 + a) (T - 1)).
    Measured away from the DIBs. An additive zero-point / scattered-light error gives a = -offset, which
    rescales the DIB depth by the same factor."""
    from scipy.optimize import least_squares
    m = (WAVE > lo) & (WAVE < hi) & ~((WAVE > excl[0]) & (WAVE < excl[1])) & np.isfinite(T)
    out = []
    for e in eps:
        mm = m & np.isfinite(e['flux']) & np.isfinite(e['err']) & (e['err'] > 0)
        x = WAVE[mm] - 858.0; y = e['flux'][mm]; ey = e['err'][mm]; Tm = T[mm]
        r = least_squares(lambda p: (y - (p[0] + p[1] * x) * (1 + (1 + p[2]) * (Tm - 1))) / ey, [1, 0, 0])
        out.append(r.x[2])
    return np.array(out)


def global_epoch_params(eps, T, Ts, excl=(860.9, 865.6), lo=847.0, hi=869.5):
    """Per-epoch instrument/stellar parameters measured AWAY from the DIBs:
    F = (c0 + c1 x + c2 x^2) * [T - beta dTs/dv - gam dT/dlam + kap d2T/dlam2] with depth scale a on (T-1).
    Returns array (n_epochs, 4): beta (km/s), gam (nm), kap (nm^2), a."""
    from scipy.optimize import least_squares
    from dibvar.fit import C_KMS
    m = (WAVE > lo) & (WAVE < hi) & ~((WAVE > excl[0]) & (WAVE < excl[1])) & np.isfinite(T)
    dTs = np.gradient(Ts, WAVE) * WAVE / C_KMS; dT = np.gradient(T, WAVE); d2T = np.gradient(dT, WAVE)
    out = []
    for e in eps:
        mm = m & np.isfinite(e['flux']) & np.isfinite(e['err']) & (e['err'] > 0)
        x = WAVE[mm] - 858.0; y = e['flux'][mm]; ey = e['err'][mm]
        Tm, a1, a2, a3 = T[mm], dTs[mm], dT[mm], d2T[mm]
        def model(p):
            c0, c1, c2, beta, gam, kap, a = p
            base = Tm - beta * a1 - gam * a2 + kap * a3
            return (c0 + c1 * x + c2 * x * x) * (1 + (1 + a) * (base - 1))
        r = least_squares(lambda p: (y - model(p)) / ey, [1, 0, 0, 0, 0, 0, 0],
                          bounds=([0.5, -1, -1, -300, -0.05, -0.01, -0.5], [1.5, 1, 1, 300, 0.05, 0.01, 0.5]))
        out.append(r.x[3:])
    return np.array(out)


def fit_fixed(e, T, Ts, prm, mu, s, halfwin=1.2):
    """DIB-window fit with the instrument/stellar model fixed (prm = beta, gam, kap, a). Free: linear continuum + delta."""
    from scipy.optimize import least_squares
    from dibvar.fit import C_KMS
    beta, gam, kap, a = prm
    m = (np.abs(WAVE - mu) < halfwin) & np.isfinite(e['flux']) & np.isfinite(e['err']) & (e['err'] > 0)
    x = WAVE[m]; y = e['flux'][m]; ey = e['err'][m]
    dTs = (np.gradient(Ts, WAVE) * WAVE / C_KMS)[m]; dT = np.gradient(T, WAVE)[m]
    d2T = np.gradient(np.gradient(T, WAVE), WAVE)[m]
    base = T[m] - beta * dTs - gam * dT + kap * d2T
    base = 1 + (1 + a) * (base - 1)
    g = np.exp(-0.5 * ((x - mu) / s) ** 2); xc = x - mu
    r = least_squares(lambda p: (y - (p[0] + p[1] * xc) * base * (1 - p[2] * g)) / ey, [1, 0, 0])
    return r.x[2] * s * np.sqrt(2 * np.pi) * 10


def star_stats(eps, abs_window_fit=True, static_dib_depth=0.0, trend_frac=0.0, shape='linear'):
    """static_dib_depth > 0: multiply every epoch by a constant Gaussian DIB (MU, SIG) of that depth.
    Applied to control stars, this tests whether the mere presence of a DIB inflates the window scatter."""
    eps = [e for e in eps if not bool(e['contam']) and e['nccd'] >= 2]
    if static_dib_depth > 0:
        g = np.exp(-0.5 * ((WAVE - MU) / SIG) ** 2)
        # trend_frac: rms fractional change of the DIB depth over the DR4 baseline, linear in time
        # (P1 has rms 1/sqrt(3) on [-1, 1], hence the sqrt(3))
        x = lambda t: 2 * (t - 1666.0) / (3671.0 - 1666.0) - 1
        if shape == 'step':   # +-1 step at mid-baseline, scaled so sqrt(3)*x has rms 1 like the linear case
            x = lambda t: (1.0 if t > 0.5 * (1666.0 + 3671.0) else -1.0) / np.sqrt(3)
        g2 = np.exp(-0.5 * ((WAVE - MU2) / SIG2) ** 2)
        eps = [dict(e, flux=e['flux'] * (1 - static_dib_depth * (1 + np.sqrt(3) * trend_frac * x(e['t'])) * g)
                    * (1 - 0.9 * static_dib_depth * (1 + np.sqrt(3) * trend_frac * x(e['t'])) * g2))
               for e in eps]
    if len(eps) < 15:
        return None
    T = median_template(eps)
    ab = fit_absolute(T) if abs_window_fit else None
    EW = ab['EW'] * 1000 if ab else np.nan
    Ts = stellar_only(T, ab['mu'], ab['sigma'], ab['A']) if (ab and ab['EW'] > 0.05) else T
    sd = series(eps, T, Ts, MU, SIG)
    sc = [series(eps, T, T, c, SIG) for c in CTRL]
    n = min(len(sd), *[len(s) for s in sc])
    if n < 15:
        return None
    t = np.array([r['t'] for r in sd])
    keep_t = set(t)
    for s in sc:
        keep_t &= {r['t'] for r in s}
    sel = lambda s: np.array([r['dEW'] for r in s if r['t'] in keep_t]) * 1000
    d = sel(sd); C = np.array([sel(s) for s in sc])
    sele = lambda s: np.array([r['edEW'] for r in s if r['t'] in keep_t]) * 1000
    seriesA = dict(t=np.array([r['t'] for r in sd if r['t'] in keep_t]), d=d, e=sele(sd), C=C, Ce=np.array([sele(s) for s in sc]),
                   beta=np.array([r['beta'] for r in sd if r['t'] in keep_t]), gam=np.array([r['gam'] for r in sd if r['t'] in keep_t]),
                   kap=np.array([r['kap'] for r in sd if r['t'] in keep_t]))
    eps_k = [e for e in eps if e['t'] in keep_t]
    # broad 864.8 nm DIB: absolute fit + method-A differential series with its own control windows
    ab2 = fit_absolute(T, win=(863.0, 866.3), mu0=MU2, s0=SIG2, sbounds=(0.3, 1.0), dmu=0.3)
    out_EW2 = ab2['EW'] * 1000
    s2 = series(eps_k, T, Ts, MU2, SIG2, halfwin=HW2)
    c2 = [series(eps_k, T, T, c, SIG2, halfwin=HW2) for c in CTRL2]
    if len(s2) == len(eps_k) and all(len(c) == len(eps_k) for c in c2):
        seriesB = dict(t=np.array([r['t'] for r in s2]), d=np.array([r['dEW'] for r in s2]) * 1000,
                       e=np.array([r['edEW'] for r in s2]) * 1000,
                       C=np.array([[r['dEW'] for r in c] for c in c2]) * 1000,
                       Ce=np.array([[r['edEW'] for r in c] for c in c2]) * 1000)
    else:
        seriesB = None
    tk = np.array([e['t'] for e in eps_k])
    X = covariates(eps_k, tk)
    out = dict(n=len(d), EW0_mA=EW, mu_fit=ab['mu'] if ab else np.nan)
    # Method A
    out['A_sdib'] = robust_std(d); out['A_sctl'] = np.median([robust_std(c) for c in C])
    # Method B
    dB = decorrelate(d, X); CB = np.array([decorrelate(c, X) for c in C])
    out['B_sdib'] = robust_std(dB); out['B_sctl'] = np.median([robust_std(c) for c in CB])
    # Method C: add control common mode (leave-one-out for control windows themselves)
    cm = np.median(CB, axis=0)
    dC = decorrelate(dB, cm[:, None])
    CC = []
    for j in range(len(CB)):
        cm_j = np.median(np.delete(CB, j, axis=0), axis=0)
        CC.append(decorrelate(CB[j], cm_j[:, None]))
    out['C_sdib'] = robust_std(dC); out['C_sctl'] = np.median([robust_std(c) for c in CC])
    # Method D: A + regress out the per-epoch absorption-depth scale (applied identically to all windows)
    a = depth_scale(eps_k, T)
    out['a_std'] = robust_std(a)
    dD = decorrelate(d, a[:, None]); CD = np.array([decorrelate(c, a[:, None]) for c in C])
    out['D_sdib'] = robust_std(dD); out['D_sctl'] = np.median([robust_std(c) for c in CD])
    out['corr_a_dib'] = np.corrcoef(a, d)[0, 1]
    # Method E: instrument/stellar terms measured outside the DIB region, then fixed in every window
    P = global_epoch_params(eps_k, T, Ts)
    dE = np.array([fit_fixed(e, T, Ts, p, MU, SIG) for e, p in zip(eps_k, P)]) * 1000
    CE = np.array([[fit_fixed(e, T, T, p, c, SIG) for e, p in zip(eps_k, P)] for c in CTRL]) * 1000
    out['E_sdib'] = robust_std(dE); out['E_sctl'] = np.median([robust_std(c) for c in CE])
    SE = np.array([[fit_fixed(e, T, T, p, c, SIG) for e, p in zip(eps_k, P)] for c in STELLAR_WIN]) * 1000
    out['E_sstel'] = np.median([robust_std(c) for c in SE])
    # Method F: E + regress out the star's own stellar-line-window series (same regressors for all windows)
    Xs = SE.T
    dF = decorrelate(dE, Xs); CF = np.array([decorrelate(c, Xs) for c in CE])
    out['F_sdib'] = robust_std(dF); out['F_sctl'] = np.median([robust_std(c) for c in CF])
    out['corr_dib_stel'] = np.nanmean([np.corrcoef(dE, c)[0, 1] for c in SE])
    out['gam_std'] = robust_std(P[:, 1]); out['kap_std'] = robust_std(P[:, 2])
    out['corr_dE_kap'] = np.corrcoef(dE, P[:, 2])[0, 1]; out['corr_dE_gam'] = np.corrcoef(dE, P[:, 1])[0, 1]
    out['corr_dE_a'] = np.corrcoef(dE, P[:, 3])[0, 1]; out['corr_dE_beta'] = np.corrcoef(dE, P[:, 0])[0, 1]
    # structure function: robust variance of pairwise differences / 2 in lag bins (white noise -> flat)
    ti = np.array([e['t'] for e in eps_k])
    for name, v in [('dib', dE)] + [(f'c{j}', c) for j, c in enumerate(CE)]:
        for lab, (l0, l1) in LAGS.items():
            ii, jj = np.triu_indices(len(ti), 1)
            lag = np.abs(ti[jj] - ti[ii]); m = (lag >= l0) & (lag < l1)
            out[f'SF_{name}_{lab}'] = (robust_std(v[jj[m]] - v[ii[m]]) ** 2 / 2) if m.sum() >= 5 else np.nan
    out['_series'] = dict(E=(ti, dE, CE), A=seriesA, B=seriesB)
    out['EW2_mA'] = out_EW2; out['mu2_fit'] = ab2['mu']; out['sig2_fit'] = ab2['sigma']
    return out


def _k2(ratio2, ctl, bins):
    """Null calibration k^2 per Teff bin from control stars (global median if a bin has < 5 controls)."""
    glob = np.median(ratio2[ctl])
    k2 = np.full(len(ratio2), glob)
    for b in np.unique(bins):
        m = (bins == b) & ctl
        if m.sum() >= 5:
            k2[bins == b] = np.median(ratio2[m])
    return k2


def population(df, method, nboot=2000, seed=1):
    """Inverse-variance-weighted f^2 for reddened stars after the control-calibrated (Teff-binned) null,
    with a bootstrap error and a cross-validated null on control stars."""
    rng = np.random.default_rng(seed)
    sd, sc = df[f'{method}_sdib'].values, df[f'{method}_sctl'].values
    ctl = (df.grp.values == 'control'); red = (df.grp.values == 'reddened')
    bins = np.array([str(x) for x in df['teff_bin']]) if 'teff_bin' in df else np.zeros(len(df), str)
    ratio2 = sd ** 2 / sc ** 2
    ok = np.isfinite(ratio2) & (df.n.values >= 15)
    k2 = _k2(np.where(ok, ratio2, np.nan), ctl & ok, bins)
    EW = df.EW0_mA.values; n = df.n.values
    EWnom = np.nanmedian(EW[red])

    def wstat(X, ew, idx):
        q = X[idx] / ew[idx] ** 2
        sig = np.sqrt(2.0 / n[idx]) * 1.3 * (k2[idx] * sc[idx] ** 2) / ew[idx] ** 2
        w = 1 / sig ** 2
        m = np.isfinite(q) & np.isfinite(w)
        q, w = q[m], w[m]
        est = np.sum(w * q) / np.sum(w)
        bs = []
        for _ in range(nboot):
            j = rng.integers(0, len(q), len(q)); bs.append(np.sum(w[j] * q[j]) / np.sum(w[j]))
        return est, np.std(bs), np.sqrt(max(np.percentile(bs, 95), 0)), len(q), 1 / np.sqrt(np.sum(w))

    X = sd ** 2 - k2 * sc ** 2
    res = dict(method=method, k_med=np.sqrt(np.nanmedian(k2[ctl & ok])),
               ctl_ratio_med=np.nanmedian(np.sqrt(ratio2[ctl & ok])), red_ratio_med=np.nanmedian(np.sqrt(ratio2[red & ok])))
    idx = np.where(red & ok & (EW > 30))[0]
    res['red_f2'], res['red_f2_err'], res['red_frms_95ul'], res['red_n'], res['red_f2_formal'] = wstat(X, EW, idx)
    res['red_f2_signif'] = res['red_f2'] / res['red_f2_err']
    # cross-validated null on controls (nominal EW), weighted the same way
    cidx = np.where(ctl & ok)[0]; vals = []
    for _ in range(30):
        perm = rng.permutation(cidx); a, b = perm[: len(perm) // 2], perm[len(perm) // 2:]
        cal = np.zeros(len(df), bool); cal[a] = True
        k2cv = _k2(np.where(ok, ratio2, np.nan), cal, bins)
        q = (sd[b] ** 2 - k2cv[b] * sc[b] ** 2) / EWnom ** 2
        w = 1 / (np.sqrt(2.0 / n[b]) * 1.3 * k2cv[b] * sc[b] ** 2 / EWnom ** 2) ** 2
        vals.append(np.nansum(w * q) / np.nansum(w))
    res['ctl_f2_cv'] = np.mean(vals); res['ctl_f2_cv_spread'] = np.std(vals)
    return res
