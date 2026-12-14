"""Go/no-go sample v2: reddened stars ranked by their expected information on f^2 (inverse variance), plus
unreddened controls matched in Teff bin, G_RVS and vbroad to the selected reddened stars.
Noise law and EW/E(BP-RP) come from the first 16 go/no-go chunks + pilot (see notes/LOG.md)."""
import numpy as np, pandas as pd
NOISE = (0.485, 0.136)      # log10 s[mA] = a + b * G_RVS (per-epoch DIB-window scatter, method E)
KEW = 144.0                 # mA per mag of E(BP-RP)
h = pd.read_csv('data/hot_bright.csv')
base = h[(h.fraction_emission_lines == 0) & (h.fraction_double_lined < 0.05) & (h.nb_transits_total >= 30) & (h.vbroad < 250)]
red = base[base.ebpminrp > 0.3].copy()
s = 10 ** (NOISE[0] + NOISE[1] * red.grvs_mag.clip(lower=4.5)); EW = KEW * red.ebpminrp
red['sig_f2'] = np.sqrt(2 / (0.8 * red.nb_transits_total)) * s ** 2 / EW ** 2
red['w'] = 1 / red.sig_f2 ** 2
red = red.sort_values('w', ascending=False)
red['info_cum'] = red.w.cumsum() / red.w.sum()
top = red.head(600).copy(); top['grp'] = 'reddened'
print('top 600 carry %.1f%% of the information; G_RVS median %.2f, max %.2f; Teff median %.0f' %
      (100 * top.info_cum.iloc[-1], top.grvs_mag.median(), top.grvs_mag.max(), top.teff.median()))
pool = base[base.ebpminrp < 0.15].copy()
bins = [10000, 13000, 15000, 17500, 20000, 25000, 60000]
top['teff_bin'] = pd.cut(top.teff, bins).astype(str); pool['teff_bin'] = pd.cut(pool.teff, bins).astype(str)
used = set(); ctl_rows = []
for _, r in top.head(300).iterrows():   # controls for the 300 highest-weight stars
    c = pool[(pool.teff_bin == r.teff_bin) & ~pool.source_id.isin(used)]
    if len(c) == 0:
        c = pool[~pool.source_id.isin(used)].nlargest(50, 'teff')   # hottest available
    dd = ((c.grvs_mag - r.grvs_mag) / 0.4) ** 2 + ((c.vbroad - r.vbroad) / 40) ** 2 + ((np.log10(c.teff) - np.log10(r.teff)) / 0.03) ** 2
    j = dd.idxmin(); used.add(c.loc[j, 'source_id'])
    row = c.loc[j].copy(); row['grp'] = 'control'; row['matched_to'] = r.source_id; row['teff_bin'] = r.teff_bin
    ctl_rows.append(row)
ctl = pd.DataFrame(ctl_rows)
out = pd.concat([top, ctl]); out.to_csv('samples/gonogo_v2_sample.csv', index=False)
for c_ in ['teff', 'grvs_mag', 'vbroad', 'ebpminrp']:
    print(f"{c_:9s} reddened(top300) med {top.head(300)[c_].median():9.2f}   control med {ctl[c_].median():9.2f}")
