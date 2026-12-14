"""Second-round injection tests (v0.4), on the raw epoch spectra, through the full method-A pipeline
(median template, absolute fit, stellar-only template, per-epoch fit, 5-sigma clip, linear trend).
1. Real-band injection: in each final reddened star, the star's OWN fitted 862.1 nm band is rescaled by a
   linear trend with rms f over the baseline (f = 0.02 ... 0.30), F' = F (1 - A(1+sqrt3 f x) g) / (1 - A g).
   Recovered minus original trend coefficient gives the recovery per star and amplitude, including any loss
   to clipping in high-S/N stars.
2. Static nulls at several band strengths: controls with a constant synthetic band of EW 100, 200, 310 and
   450 mA (864.8 nm band with the observed median EW ratio 1.5), to test whether the null bias is fractional
   or additive.
Control-window series (for the per-star error scale) are taken from the lk3 run; they are not affected by
the injected bands. Usage: python3 scripts/injection_v04.py data/work/lk3 data/raw/gonogo -> <pre>_inj_v04.npy"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from concurrent.futures import ProcessPoolExecutor
from dibvar.io import load_epochs
from dibvar.fit import WAVE, median_template, fit_absolute, stellar_only, series, gauss
from dibvar.gonogo import MU, SIG, MU2, SIG2
from dibvar.constraint import load
pre, raw = sys.argv[1], sys.argv[2]
FS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]
EWS = [100.0, 200.0, 310.0, 450.0]
x = lambda t: 2 * (t - 1666.0) / (3671.0 - 1666.0) - 1
df, S = load(pre)
RED = set(df[(df.grp == 'reddened') & (df.EW0_mA > 30) & (df.EW2_mA > 30)].source_id)
CTL = set(df[df.grp == 'control_staticDIB'].source_id)

def run(eps):
    T = median_template(eps); ab = fit_absolute(T)
    Ts = stellar_only(T, ab['mu'], ab['sigma'], ab['A']) if ab['EW'] > 0.05 else T
    sd = series(eps, T, Ts, MU, SIG)
    return dict(t=np.array([r['t'] for r in sd]), d=np.array([r['dEW'] for r in sd]) * 1000,
                e=np.array([r['edEW'] for r in sd]) * 1000, EW0=ab['EW'] * 1000)

def work(f):
    out = {}
    for sid, eps in load_epochs(f).items():
        if sid not in RED and sid not in CTL: continue
        eps = [e for e in eps if not bool(e['contam']) and e['nccd'] >= 2]
        if len(eps) < 15: continue
        try:
            if sid in RED:
                ab = fit_absolute(median_template(eps)); g = gauss(WAVE, ab['mu'], ab['sigma']); D = 1 - ab['A'] * g
                for fv in FS:
                    ee = [dict(e, flux=e['flux'] * (1 - ab['A'] * (1 + np.sqrt(3) * fv * x(e['t'])) * g) / D) for e in eps]
                    out[(sid, 'red', fv)] = run(ee)
            if sid in CTL:
                g1 = np.exp(-0.5 * ((WAVE - MU) / SIG) ** 2); g2 = np.exp(-0.5 * ((WAVE - MU2) / SIG2) ** 2)
                for ew in EWS:
                    a1 = ew / (SIG * np.sqrt(2 * np.pi) * 1e4); a2 = 1.5 * a1 * SIG / SIG2
                    ee = [dict(e, flux=e['flux'] * (1 - a1 * g1) * (1 - a2 * g2)) for e in eps]
                    out[(sid, 'null', ew)] = run(ee)
        except Exception as ex:
            print('fail', sid, ex, flush=True)
    return out

if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(raw, 'chunk_*.csv')))
    res = {}
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for i, o in enumerate(ex.map(work, files)):
            res.update(o)
            if i % 20 == 0: print(f'{i}/{len(files)} chunks, {len(res)} series', flush=True)
    np.save(pre + '_inj_v04.npy', res, allow_pickle=True)
    print('done', len(res))
