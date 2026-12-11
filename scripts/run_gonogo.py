"""Run go/no-go statistics on downloaded chunks. Usage: python scripts/run_gonogo.py samples/gonogo_all.csv data/raw out_prefix"""
import sys, glob, os, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from dibvar.io import load_epochs
from dibvar.gonogo import star_stats, population
from concurrent.futures import ProcessPoolExecutor

CTL_IDS = set()

def work(args):
    f, ctl_ids = args
    rows = []
    for sid, eps in load_epochs(f).items():
        # env EXTRA_INJ="0.01,0.05": extra injection-recovery groups control_trend<N>pct; ONLY_CONTROLS=1 skips the rest
        extra = [float(x) for x in os.environ.get('EXTRA_INJ', '').split(',') if x]
        steps = [float(x) for x in os.environ.get('EXTRA_STEP', '').split(',') if x]
        if os.environ.get('ONLY_CONTROLS') and sid not in ctl_ids:
            continue
        runs = [(0.0, None, 0.0)] + ([(0.065, 'control_staticDIB', 0.0), (0.065, 'control_trend2pct', 0.02)]
                                     + [(0.065, f'control_trend{round(100*x)}pct', x) for x in extra]
                                     + [(0.065, f'control_step{round(100*x)}pct', x) for x in steps] if sid in ctl_ids else [])
        for depth, grp, tf in runs:
            try:
                r = star_stats(eps, static_dib_depth=depth, trend_frac=tf, shape='step' if (grp or '').startswith('control_step') else 'linear')
            except Exception:
                r = None
            if r:
                r['source_id'] = sid; r['grp_override'] = grp; rows.append(r)
    return rows

if __name__ == '__main__':
    smp = pd.read_csv(sys.argv[1]).drop_duplicates('source_id').set_index('source_id')
    files = sorted(glob.glob(os.path.join(sys.argv[2], 'chunk_*.csv')))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        ctl_ids = set(smp.index[smp.grp == 'control'])
        rows = [r for rs in ex.map(work, [(f, ctl_ids) for f in files]) for r in rs]
    df = pd.DataFrame(rows).set_index('source_id').join(smp[[c for c in ['grp', 'teff_bin', 'pair', 'teff', 'vbroad', 'grvs_mag', 'ebpminrp', 'parallax', 'ag', 'pmra', 'pmdec', 'rv_amplitude_robust'] if c in smp]], how='left').reset_index()
    df['grp'] = np.where(df.grp_override.notna(), df.grp_override, df.grp)
    # binaries with large RV amplitude leak orbital motion into the DIB window -> separate group
    df.loc[(df.grp == 'reddened') & (df.rv_amplitude_robust > 40), 'grp'] = 'reddened_SB1'
    # photometric Teff must agree that the star is hot (RV-template Teff >= 10 kK was the selection)
    df.loc[(df.grp.str.startswith('control') | (df.grp == 'reddened')) & ~(df.teff >= 10000), 'grp'] = 'excluded_cool'
    df['teff_bin'] = pd.cut(df.teff, [10000, 13000, 15000, 17500, 20000, 25000, 60000]).astype(str)
    series = {(sid, g): sr for sid, g, sr in zip(df.source_id, df.grp, df['_series'])}
    np.save(sys.argv[3] + '_series.npy', series, allow_pickle=True)
    df = df.drop(columns=['_series'])
    df.to_csv(sys.argv[3] + '_stars.csv', index=False)
    print(f"stars: {len(df)}  (reddened {sum(df.grp.str.startswith('reddened'))}, control {sum(df.grp=='control')}) from {len(files)} chunks")
    main = df[~df.grp.str.startswith('control_')]
    out = pd.DataFrame([population(main, m) for m in 'ABCDEF'])
    inj = df[df.grp.isin(['control', 'control_staticDIB'])].copy()
    for m in 'ABCDEF':
        r = (inj[f'{m}_sdib'] / inj[f'{m}_sctl']).groupby(inj.grp).median()
        print(f"method {m}: DIB-window/control ratio  controls {r.get('control', np.nan):.3f}   controls + static DIB {r.get('control_staticDIB', np.nan):.3f}")
    out.to_csv(sys.argv[3] + '_population.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(out.round(5).T.to_string())

    # structure function summary (method E): DIB window vs control windows, per group
    lags = ['lt10d', '10to200d', '200to700d', 'gt700d']
    for g, sub in df.groupby('grp'):
        dib = [np.nanmedian(sub[f'SF_dib_{l}']) for l in lags]
        ctl = [np.nanmedian(np.nanmedian(sub[[f'SF_c{j}_{l}' for j in range(4)]].values, axis=1)) for l in lags]
        print(f"SF {g:18s} DIB  " + "  ".join(f"{l}:{v:7.1f}" for l, v in zip(lags, dib)))
        print(f"SF {g:18s} CTRL " + "  ".join(f"{l}:{v:7.1f}" for l, v in zip(lags, ctl)))

    # interstellar vs stellar: does the method-E excess variance scale with EW^2 or with luminosity?
    red = df[df.grp == 'reddened'].copy(); ctl = df[df.grp == 'control']
    k2 = np.nanmedian((ctl.E_sdib / ctl.E_sctl) ** 2)
    red['X'] = red.E_sdib ** 2 - k2 * red.E_sctl ** 2
    red['M_rvs'] = red.grvs_mag + 5 * np.log10(red.parallax.clip(lower=1e-3)) - 10 - 0.6 * red.ag.fillna(0)
    ok = red[['X', 'EW0_mA', 'M_rvs']].notna().all(1) & (red.parallax / 1 > 0)
    r = red[ok]
    A = np.c_[np.ones(len(r)), (r.EW0_mA / 250) ** 2, r.M_rvs - r.M_rvs.median()]
    coef, res, *_ = np.linalg.lstsq(A, r.X.values, rcond=None)
    resid = r.X.values - A @ coef; cov = np.linalg.inv(A.T @ A) * np.var(resid) * len(r) / (len(r) - 3)
    print(f"excess-variance regression (n={len(r)}): X = {coef[0]:.1f} + {coef[1]:.1f}*(EW/250mA)^2 + {coef[2]:.1f}*(M_rvs - med)   "
          f"errors {np.sqrt(np.diag(cov)).round(1)}")
    from scipy.stats import spearmanr
    print('spearman X vs EW:', np.round(spearmanr(r.X, r.EW0_mA), 3), '  X vs M_rvs:', np.round(spearmanr(r.X, r.M_rvs), 3))
    q = pd.qcut(r.M_rvs, 3, labels=['luminous', 'mid', 'faint'])
    for g, sub in df.groupby('grp'):
        print(f"stellar-line windows / control windows (method E), {g:18s}: {np.nanmedian(sub.E_sstel / sub.E_sctl):.3f}   DIB window / control: {np.nanmedian(sub.E_sdib / sub.E_sctl):.3f}")
    print(r.groupby(q, observed=True).agg(n=('X', 'size'), X_med=('X', 'median'), EW_med=('EW0_mA', 'median'), M_med=('M_rvs', 'median')).round(1))
