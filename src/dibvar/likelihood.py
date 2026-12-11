"""Population likelihoods for DIB variability from per-epoch dEW series (method A).

Per star i we have dEW_t (DIB window), formal errors e_t, and the same for J control windows.
Noise model:  sigma_t = k * lambda_i * e_t
  lambda_i : per-star error rescaling, robust std of the control-window normalised residuals
  k        : DIB-window/control-window calibration, from the static-DIB null (controls with a constant injected
             DIB), per Teff bin; it absorbs the fit degeneracy between the DIB and the shift/LSF terms.

1) "white" model: dEW_t ~ T_nu(mu_i, sigma_t^2 + f^2 EW_i^2)    (Student-t with nu dof; nu=inf -> Gaussian)
2) "slow" model:  dEW_t = mu_i + sum_k a_ik P_k(x_t) + noise,   a_ik ~ N(0, g^2 EW_i^2)
   x = time mapped to [-1, 1] over the Gaia baseline; only the trend coefficients enter the likelihood, so
   epoch-to-epoch (fast) stellar noise averages down.  f_slow^2 = g^2 * sum_k 1/(2k+1) is the rms of the slow
   component over the baseline, in units of EW^2.
Both return a profile log-likelihood on a grid of the variance parameter (negative values allowed down to
the point where a variance would turn negative, so the estimator is unbiased under the null).
"""
import numpy as np
from numpy.polynomial import legendre as L
from scipy.special import gammaln

T0, T1 = 1666.0, 3671.0       # DR4 epoch span in BJD-2455197.5 (2014-07-25 .. 2020-01-20)


def robust_std(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) > 3 else np.nan


def star_lambda(C, Ce):
    """Per-star error rescaling from control windows."""
    vals = []
    for c, ce in zip(C, Ce):
        z = (c - np.median(c)) / ce
        vals.append(robust_std(z))
    return np.nanmedian(vals)


def prepare(series_A, EW, k, clip=5.0):
    """Return (t, d, sigma) for the DIB window after outlier clipping, and lambda."""
    t, d, e = series_A['t'], series_A['d'], series_A['e']
    lam = star_lambda(series_A['C'], series_A['Ce'])
    sig = k * lam * e
    ok = np.isfinite(d) & np.isfinite(sig) & (sig > 0)
    t, d, sig = t[ok], d[ok], sig[ok]
    r = (d - np.median(d)) / sig
    m = np.abs(r) < clip
    return t[m], d[m], sig[m], lam


# ---------------------------------------------------------------- white (epoch-variance) model
def _tlogpdf(r, s2, nu):
    if np.isinf(nu):
        return -0.5 * (r * r / s2 + np.log(2 * np.pi * s2))
    sc2 = s2 * (nu - 2) / nu
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * sc2)
            - (nu + 1) / 2 * np.log1p(r * r / (nu * sc2)))


def white_loglike(stars, f2_grid, nu=np.inf):
    """stars: list of (d, sig, EW). Returns total log-likelihood on f2_grid (mu_i profiled)."""
    tot = np.zeros(len(f2_grid))
    for d, sig, EW in stars:
        for j, f2 in enumerate(f2_grid):
            s2 = sig ** 2 + f2 * EW ** 2
            if np.any(s2 <= 0):
                tot[j] = -np.inf; continue
            w = 1 / s2; mu = np.sum(w * d) / np.sum(w)
            for _ in range(3 if np.isfinite(nu) else 0):   # IRLS refinement of mu for Student-t
                r = d - mu; sc2 = s2 * (nu - 2) / nu
                ww = (nu + 1) / (nu * sc2 + r * r); mu = np.sum(ww * d) / np.sum(ww)
            tot[j] += np.sum(_tlogpdf(d - mu, s2, nu))
    return tot


# ---------------------------------------------------------------- slow (trend) model
def trend_coeffs(t, d, sig, order=2):
    x = 2 * (t - T0) / (T1 - T0) - 1
    V = L.legvander(x, order)                      # columns P0..P_order
    W = 1 / sig ** 2
    A = V.T @ (V * W[:, None]); b = V.T @ (W * d)
    cov = np.linalg.inv(A); a = cov @ b
    return a[1:], cov[1:, 1:]                       # drop the mean


def slow_loglike(stars, g2_grid, order=2):
    """stars: list of (t, d, sig, EW). a_i ~ N(0, Cov_i + g2 EW_i^2 I)."""
    return slow_loglike_per_star(stars, g2_grid, order).sum(0)


def slow_loglike_per_star(stars, g2_grid, order=2):
    """Per-star log-likelihood rows (n_stars x n_grid); summing resampled rows gives a cheap bootstrap."""
    out = np.zeros((len(stars), len(g2_grid)))
    for i, (t, d, sig, EW) in enumerate(stars):
        out[i] = _slow_one(t, d, sig, EW, g2_grid, order)
    return out


def _slow_one(t, d, sig, EW, g2_grid, order):
    tot = np.zeros(len(g2_grid))
    for _ in [0]:
        a, cov = trend_coeffs(t, d, sig, order)
        for j, g2 in enumerate(g2_grid):
            S = cov + g2 * EW ** 2 * np.eye(len(a))
            try:
                sign, logdet = np.linalg.slogdet(S)
                if sign <= 0:
                    tot[j] = -np.inf; continue
                tot[j] += -0.5 * (a @ np.linalg.solve(S, a) + logdet + len(a) * np.log(2 * np.pi))
            except np.linalg.LinAlgError:
                tot[j] = -np.inf
    return tot


def summarize(grid, ll):
    """MLE and 95% one-sided upper limit (profile likelihood, Delta lnL = 1.35) on the variance parameter."""
    ok = np.isfinite(ll)
    g, l = grid[ok], ll[ok]
    j = np.argmax(l); mle = g[j]
    above = g[(g > mle) & (l < l[j] - 1.35)]
    ul = above.min() if len(above) else np.nan
    lo = g[(g < mle) & (l < l[j] - 0.5)]; hi = g[(g > mle) & (l < l[j] - 0.5)]
    err = ((hi.min() if len(hi) else np.nan) - (lo.max() if len(lo) else np.nan)) / 2
    return dict(mle=mle, err=err, ul95=ul, dlnL0=l[j] - np.interp(0, g, l))


def _slow_one_frac(bands, g2_grid, order):
    """Slow model in fractional units for one star, one or several DIB bands assumed to share the same
    fractional trend: per-band coefficient estimates are combined by inverse variance.
    bands: list of (t, d/EW, sig/EW)."""
    Pinv, b = 0, 0
    for t, d, sig in bands:
        a, cov = trend_coeffs(t, d, sig, order)
        ci = np.linalg.inv(cov); Pinv = Pinv + ci; b = b + ci @ a
    cov = np.linalg.inv(Pinv); a = cov @ b
    tot = np.zeros(len(g2_grid))
    for j, g2 in enumerate(g2_grid):
        S = cov + g2 * np.eye(len(a))
        sign, logdet = np.linalg.slogdet(S)
        if sign <= 0:
            tot[j] = -np.inf; continue
        tot[j] = -0.5 * (a @ np.linalg.solve(S, a) + logdet + len(a) * np.log(2 * np.pi))
    return tot
