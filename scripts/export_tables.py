"""Export the per-star products of a pipeline run as plain tables.
Usage: python3 scripts/export_tables.py data/work/<prefix> results/
Writes stars.csv (per-star summary) and epoch_series.csv.gz (one row per star, group and epoch:
time, dEW and error in mÅ for the 862.1 nm band, plus fitted nuisance terms beta, gamma, kappa when present)."""
import sys, numpy as np, pandas as pd
pre, out = sys.argv[1], sys.argv[2].rstrip('/') + '/'
st = pd.read_csv(pre + '_stars.csv')
cols = ['source_id', 'grp', 'n', 'teff', 'vbroad', 'grvs_mag', 'ebpminrp', 'parallax', 'pmra', 'pmdec',
        'rv_amplitude_robust', 'EW0_mA', 'mu_fit', 'EW2_mA']
st[[c for c in cols if c in st]].to_csv(out + 'stars.csv', index=False)
S = np.load(pre + '_series.npy', allow_pickle=True).item(); rows = []
for (sid, grp), ser in S.items():
    A = ser['A']
    for j, t in enumerate(A['t']):
        r = dict(source_id=sid, grp=grp, t_bjd_m2455197p5=t, dEW_mA=A['d'][j], err_mA=A['e'][j])
        for k in ('beta', 'gam', 'kap'):
            if k in A: r[k] = A[k][j]
        rows.append(r)
pd.DataFrame(rows).to_csv(out + 'epoch_series.csv.gz', index=False, float_format='%.6g')
print(len(st), 'stars;', len(rows), 'epoch rows')
