"""Shared loading for the slow-variability constraints (band A, 862.1 nm).
load(prefix) -> (df, S): star table with the Teff-binned noise scale k calibrated on the static-DIB null,
and the per-epoch series dict. linear_coeffs(df, S, grp) -> table with, per star, the linear (P1) trend
coefficient a of dEW/EW and its variance c. For order 1 the slow likelihood is analytic:
a_i ~ N(0, c_i + s_i G), where G is the variance of the P1 coefficient in the model's units and s_i the
star's scale factor (1 for total-EW variability, f_dom^2 or H for per-cloud models, times any sweep law).
f_slow^2 (rms over the baseline) = G/3 for a linear trend."""
import numpy as np, pandas as pd
from .likelihood import prepare, robust_std, star_lambda, trend_coeffs

TEFF_EDGES = [10000, 13000, 15000, 17500, 20000, 25000, 60000]


def load(pre):
    df = pd.read_csv(pre + '_stars.csv'); S = np.load(pre + '_series.npy', allow_pickle=True).item()
    df = df[(df.teff >= 10000) & (df.n >= 15)].copy()
    df['teff_bin'] = pd.cut(df.teff, TEFF_EDGES).astype(str)

    def kraw(sid, grp):
        sA = S[(sid, grp)]['A']; lam = star_lambda(sA['C'], sA['Ce'])
        return robust_std((sA['d'] - np.median(sA['d'])) / (lam * sA['e']))
    df['kraw'] = [kraw(s, g) if (s, g) in S else np.nan for s, g in zip(df.source_id, df.grp)]
    nul = df[df.grp == 'control_staticDIB']
    df['k'] = df.teff_bin.map(nul.groupby('teff_bin').kraw.median()).fillna(nul.kraw.median())
    return df, S


def linear_coeffs(df, S, grp, ewmin=30, nmin=12, tmin=None):
    sub = df[df.grp == grp]
    if grp == 'reddened':
        sub = sub[(sub.EW0_mA > ewmin) & (sub.EW2_mA > ewmin)]
    out = []
    for r in sub.itertuples():
        t, d, sig, lam = prepare(S[(r.source_id, grp)]['A'], r.EW0_mA, r.k)
        if tmin is not None:
            m = t >= tmin; t, d, sig = t[m], d[m], sig[m]
        if len(d) < nmin: continue
        a, cov = trend_coeffs(t, d / r.EW0_mA, sig / r.EW0_mA, 1)
        out.append((r.source_id, a[0], cov[0, 0]))
    return pd.DataFrame(out, columns=['source_id', 'a', 'c'])


def loglike(a, c, s, G):
    """Total log-likelihood on a grid G (vectorised): sum_i log N(a_i | 0, c_i + s_i G)."""
    V = c[:, None] + s[:, None] * G[None, :]
    ok = V > 0
    Vs = np.where(ok, V, 1.0)
    ll = np.where(ok, -0.5 * (a[:, None] ** 2 / Vs + np.log(Vs)), -np.inf)
    return ll.sum(0)


def mle(a, c, s, G):
    return G[np.argmax(loglike(a, c, s, G))]
