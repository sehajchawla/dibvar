import numpy as np, pandas as pd
WAVE = 846.0 + 0.025*np.arange(961)
def _arr(s):
    s = str(s).strip().strip('()[]')
    return np.array([float(x) if x.strip() not in ('NaN','nan','') else np.nan for x in s.split(',')])
def load_epochs(path):
    d = pd.read_csv(path)
    out = {}
    for sid, g in d.groupby('source_id'):
        eps = []
        for _, r in g.iterrows():
            f, e = _arr(r.flux), _arr(r.flux_error)
            if len(f) != 961: continue
            eps.append(dict(t=r.obs_time_rv, wave=WAVE, flux=f, err=e, transit_id=r.transit_id,
                            nccd=r.combined_ccds, deb=r.deblended_ccds, contam=r.is_contaminated))
        eps.sort(key=lambda x: x['t'])
        out[sid] = eps
    return out
