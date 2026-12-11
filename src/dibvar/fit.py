"""Differential per-epoch DIB measurement for Gaia DR4 RVS epoch spectra.

Spectra are barycentric, so the interstellar DIB sits at a fixed wavelength
while stellar lines move with the star's RV.

1. Median template T over epochs (contains star + DIB).
2. Absolute DIB: fit T in a window with cubic-poly continuum x Gaussian -> A0, mu, sigma, EW0.
3. Per epoch e: F_e = (c0 + c1 x) * [T + beta * dT_star/dlnlam] * (1 - delta * g(lam))
     g = Gaussian(mu, sigma) with unit peak; dT_star is the derivative of the
     template with the DIB divided out (so only stellar lines respond to a shift).
     delta>0 means a deeper DIB than the median. dEW_e = delta*sqrt(2pi)*sigma
     (small-delta approximation; units Angstrom).
4. Same fit at control wavelengths (no DIB) gives an empirical null.
"""
import numpy as np
from scipy.optimize import least_squares

C_KMS = 299792.458
WAVE = 846.0 + 0.025 * np.arange(961)
DIB_GUESS = 862.33


def gauss(lam, mu, s):
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def median_template(eps):
    F = np.array([e["flux"] for e in eps])
    return np.nanmedian(F, axis=0)


def fit_absolute(T, win=(861.2, 863.6), mu0=DIB_GUESS, s0=0.2, sbounds=(0.08, 0.45), dmu=0.25):
    m = (WAVE > win[0]) & (WAVE < win[1]) & np.isfinite(T)
    x, y = WAVE[m], T[m]
    xc = x - mu0

    def model(p):
        c0, c1, c2, c3, A, mu, s = p
        return (c0 + c1 * xc + c2 * xc ** 2 + c3 * xc ** 3) * (1 - A * gauss(x, mu, s))

    p0 = [1, 0, 0, 0, 0.05, mu0, s0]
    lo = [0, -5, -5, -5, 0, mu0 - dmu, sbounds[0]]
    hi = [2, 5, 5, 5, 0.6, mu0 + dmu, sbounds[1]]
    r = least_squares(lambda p: y - model(p), p0, bounds=(lo, hi))
    c0, c1, c2, c3, A, mu, s = r.x
    cont = c0 + c1 * xc + c2 * xc ** 2 + c3 * xc ** 3
    return dict(A=A, mu=mu, sigma=s, EW=A * s * np.sqrt(2 * np.pi) * 10, rms=np.std(r.fun),
                cont_lam=x, cont=cont)


def stellar_only(T, mu, s, A):
    D = 1 - A * gauss(WAVE, mu, s)
    return T / D


def fit_delta(F, Ferr, T, Tstar, mu, s, halfwin=1.2, instr=True):
    """instr=True adds a global wavelength shift (gamma, whole template incl. DIB)
    and an LSF-width term (kappa * T'') so instrumental changes are not read as DIB changes."""
    m = (np.abs(WAVE - mu) < halfwin) & np.isfinite(F) & np.isfinite(Ferr) & (Ferr > 0) & np.isfinite(T)
    if m.sum() < 40:
        return None
    x, y, ey = WAVE[m], F[m], Ferr[m]
    Tm = T[m]
    dS = np.gradient(Tstar, WAVE)[m] * x / C_KMS          # stellar-only shift (per km/s)
    dT = np.gradient(T, WAVE)[m]                            # whole-spectrum shift (per nm)
    d2T = np.gradient(np.gradient(T, WAVE), WAVE)[m]        # LSF broadening (per nm^2)
    g = gauss(x, mu, s)
    xc = x - mu
    if instr:
        def model(p):
            c0, c1, beta, gam, kap, delta = p
            return (c0 + c1 * xc) * (Tm - beta * dS - gam * dT + kap * d2T) * (1 - delta * g)
        p0 = [1, 0, 0, 0, 0, 0]; lo = [0.5, -1, -300, -0.05, -0.01, -1]; hi = [1.5, 1, 300, 0.05, 0.01, 1]
    else:
        def model(p):
            c0, c1, beta, delta = p
            return (c0 + c1 * xc) * (Tm - beta * dS) * (1 - delta * g)
        p0 = [1, 0, 0, 0]; lo = [0.5, -1, -300, -1]; hi = [1.5, 1, 300, 1]
    r = least_squares(lambda p: (y - model(p)) / ey, p0, bounds=(lo, hi))
    J = r.jac
    dof = len(y) - len(p0)
    rc2 = np.sum(r.fun ** 2) / dof
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return None
    k = s * np.sqrt(2 * np.pi) * 10
    i = len(p0) - 1
    return dict(delta=r.x[i], dEW=r.x[i] * k, edEW=np.sqrt(cov[i, i] * max(rc2, 1)) * k,
                beta=r.x[2], gam=(r.x[3] if instr else 0), kap=(r.x[4] if instr else 0), redchi2=rc2)


def series(eps, T, Tstar, mu, s, inject=None, instr=True, halfwin=1.2):
    """inject: function t -> fractional delta to multiply into the DIB (testing)."""
    out = []
    for e in eps:
        F = e["flux"].copy()
        if inject is not None:
            F = F * (1 - inject(e["t"]) * gauss(WAVE, mu, s))
        r = fit_delta(F, e["err"], T, Tstar, mu, s, halfwin=halfwin, instr=instr)
        if r is not None:
            r["t"] = e["t"]
            out.append(r)
    return out


def chi2_const(vals, errs):
    v, e = np.asarray(vals), np.asarray(errs)
    w = 1 / e ** 2
    mu = np.sum(w * v) / np.sum(w)
    return np.sum(((v - mu) / e) ** 2), len(v) - 1
