"""Headline constraint: slow (multi-month to year) DIB variability, null-subtracted, with bootstrap over stars.
f_slow^2 = rms^2 of the slow component over the DR4 baseline in units of EW^2.
Result = MLE(reddened) - MLE(static-DIB null), bootstrap distribution of the difference.
Usage: python scripts/slow_constraint.py data/work/<prefix> [order]"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.likelihood import prepare, slow_loglike_per_star, robust_std, star_lambda

pre = sys.argv[1]; order = int(sys.argv[2]) if len(sys.argv) > 2 else 1
band = sys.argv[3] if len(sys.argv) > 3 else 'A'
subset = set(pd.read_csv(sys.argv[4]).source_id) if len(sys.argv) > 4 else None   # optional reddened id list   # A = 862.1 nm, B = 864.8 nm, AB = joint (common fractional change)
fac = sum(1 / (2 * k + 1) for k in range(1, order + 1))
df = pd.read_csv(pre + '_stars.csv'); S = np.load(pre + '_series.npy', allow_pickle=True).item()
df = df[(df.teff >= 10000) & (df.n >= 15)].copy()
df['teff_bin'] = pd.cut(df.teff, [10000, 13000, 15000, 17500, 20000, 25000, 60000]).astype(str)
def kraw(sid, grp):
    sA = S[(sid, grp)]['A']; lam = star_lambda(sA['C'], sA['Ce'])
    return robust_std((sA['d'] - np.median(sA['d'])) / (lam * sA['e']))
df['kraw'] = [kraw(s, g) if (s, g) in S else np.nan for s, g in zip(df.source_id, df.grp)]
kbin = df[df.grp == 'control_staticDIB'].groupby('teff_bin').kraw.median()
df['k'] = df.teff_bin.map(kbin).fillna(df[df.grp == 'control_staticDIB'].kraw.median())
grid = np.linspace(-0.0015, 0.004, 1101)

from dibvar.likelihood import trend_coeffs, _slow_one_frac
def kB_raw(sid, grp):
    sB = S[(sid, grp)].get('B')
    if sB is None: return np.nan
    lam = star_lambda(sB['C'], sB['Ce'])
    return robust_std((sB['d'] - np.median(sB['d'])) / (lam * sB['e']))
df['kBraw'] = [kB_raw(s_, g) if (s_, g) in S else np.nan for s_, g in zip(df.source_id, df.grp)]
kBbin = df[df.grp == 'control_staticDIB'].groupby('teff_bin').kBraw.median()
df['kB'] = df.teff_bin.map(kBbin).fillna(df[df.grp == 'control_staticDIB'].kBraw.median())

def rows(grp, ewmin=30):
    sub = df[df.grp == grp]
    if grp == 'reddened':
        sub = sub[(sub.EW0_mA > ewmin) & (sub.EW2_mA > ewmin)]
        if subset is not None:
            sub = sub[sub.source_id.isin(subset)]
    out, ids = [], []
    for r in sub.itertuples():
        ser = S[(r.source_id, grp)]
        if band == 'A':
            t, d, sig, lam = prepare(ser['A'], r.EW0_mA, r.k)
            if len(d) >= 12: out.append(_slow_one_frac([(t, d / r.EW0_mA, sig / r.EW0_mA)], grid, order)); ids.append(r.source_id)
        elif band == 'B':
            if ser.get('B') is None or not (r.EW2_mA > 0): continue
            t, d, sig, lam = prepare(ser['B'], r.EW2_mA, r.kB)
            if len(d) >= 12: out.append(_slow_one_frac([(t, d / r.EW2_mA, sig / r.EW2_mA)], grid, order)); ids.append(r.source_id)
        else:
            if ser.get('B') is None or not (r.EW2_mA > 0): continue
            tA, dA, sA, _ = prepare(ser['A'], r.EW0_mA, r.k); tB, dB, sB, _ = prepare(ser['B'], r.EW2_mA, r.kB)
            if len(dA) >= 12 and len(dB) >= 12:
                out.append(_slow_one_frac([(tA, dA / r.EW0_mA, sA / r.EW0_mA), (tB, dB / r.EW2_mA, sB / r.EW2_mA)], grid, order))
                ids.append(r.source_id)
    return np.array(out), ids

def mle(LL):
    tot = LL.sum(0); tot[~np.isfinite(tot)] = -np.inf
    return grid[np.argmax(tot)] * fac

R, rid = rows('reddened'); N, nid = rows('control_staticDIB')
if (df.grp == 'control_trend2pct').any():   # injection-recovery: 2% rms linear trend injected at spectrum level
    I, _ = rows('control_trend2pct')
    rec = mle(I) - mle(N)
    print(f"injection (2% rms linear trend, spectral level): recovered f_slow = {100*np.sqrt(max(rec,0)):.2f}%  (f2 {rec:.6f})")
rng = np.random.default_rng(7)
bR = np.array([mle(R[rng.integers(0, len(R), len(R))]) for _ in range(2000)])
bN = np.array([mle(N[rng.integers(0, len(N), len(N))]) for _ in range(2000)])
diff = bR - bN
m_r, m_n = mle(R), mle(N)
ul = max(np.percentile(diff, 95), 0)
print(f"band {band} order {order}: reddened n={len(R)} f2={m_r:.6f} (boot sd {bR.std():.6f}); static null n={len(N)} f2={m_n:.6f} (sd {bN.std():.6f})")
print(f"  null-subtracted f_slow^2 = {m_r - m_n:.6f} ± {diff.std():.6f}  ({(m_r - m_n)/diff.std():.2f} sigma)")
print(f"  95% upper limit: f_slow < {100*np.sqrt(ul):.2f}% of EW (rms over the 5.5-yr baseline)")
pd.DataFrame(dict(boot_red=bR, boot_null=bN)).to_csv(pre + f'_slow_{band}_o{order}_boot.csv', index=False)
