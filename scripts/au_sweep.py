"""Transverse sweep of each sightline through its foreground screen over the DR4 baseline.
Screen at fraction x_c of the star distance (default 0.5, placeholder until 3D dust maps give cloud distances).
Screen material co-rotates with the Galaxy (flat rotation curve, R0 = 8.2 kpc, V0 = 236 km/s, solar motion
U,V,W = 11.1, 12.24, 7.25 km/s). Sweep = |D_c * mu_star * 4.74 - v_perp,cloud| * dt, in AU.
Writes data/work/<prefix>_sweep.csv and id lists for terciles of sweep."""
import sys, numpy as np, pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric, CartesianDifferential, ICRS
pre = sys.argv[1]; xc = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
CD = sys.argv[3] if len(sys.argv) > 3 else None   # optional <prefix>_clouddist.csv: use D50 (DR4 voxel DIB profile)
tag = '_dr4' if CD else ''
df = pd.read_csv(pre + '_stars.csv')
red = df[(df.grp == 'reddened') & (df.teff >= 10000) & (df.parallax > 0.1)].copy()
smp = pd.read_csv('samples/gonogo_all.csv').drop_duplicates('source_id').set_index('source_id')
red = red.join(smp[['ra', 'dec']], on='source_id')
d_star = 1000 / red.parallax.values                      # pc (fine for parallax/error > 5; flagged later)
D_c = xc * d_star
if CD:
    cd = pd.read_csv(CD).set_index('source_id')
    D50 = cd.reindex(red.source_id).D50_pc.values
    D_c = np.where(np.isfinite(D50), D50, D_c)
    red['f_dom'] = cd.reindex(red.source_id).f_dom.values
    print(f'screen from DR4 voxel profiles for {np.isfinite(D50).sum()}/{len(red)} stars (rest: {xc}*d)')
DT = (3671.0 - 1666.0) / 365.25                          # yr
gc_frame = Galactocentric(galcen_distance=8.2 * u.kpc, z_sun=20.8 * u.pc,
                          galcen_v_sun=CartesianDifferential([11.1, 236 + 12.24, 7.25] * u.km / u.s))
# cloud velocity: circular rotation at the cloud position, projected on the sky as seen from the Sun
c = SkyCoord(ra=red.ra.values * u.deg, dec=red.dec.values * u.deg, distance=D_c * u.pc)
g = c.transform_to(gc_frame)
R = np.hypot(g.x.value, g.y.value); phi = np.arctan2(g.y.value, g.x.value)
vx, vy = 236 * np.sin(phi), -236 * np.cos(phi)            # clockwise rotation as seen from the NGP, km/s
gcl = SkyCoord(x=g.x, y=g.y, z=g.z, v_x=vx * u.km / u.s, v_y=vy * u.km / u.s, v_z=0 * u.km / u.s, frame=gc_frame)
icl = gcl.transform_to(ICRS())
mu_cloud = np.c_[icl.pm_ra_cosdec.to_value(u.mas / u.yr), icl.pm_dec.to_value(u.mas / u.yr)]
mu_star = np.c_[red.pmra.values, red.pmdec.values]
dmu = np.hypot(*(mu_star - mu_cloud).T)                  # mas/yr, relative to the screen
red['sweep_AU'] = dmu * 1e-3 * D_c * DT                  # AU (1 mas/yr at 1 pc = 1e-3 AU/yr)
red['D_c_pc'] = D_c; red['dmu_rel'] = dmu
red[['source_id', 'sweep_AU', 'D_c_pc', 'dmu_rel', 'EW0_mA', 'grvs_mag']].to_csv(pre + f'_sweep{tag}.csv', index=False)
q = red.sweep_AU.quantile([1 / 3, 2 / 3]).values
for lab, m in [('low', red.sweep_AU <= q[0]), ('mid', (red.sweep_AU > q[0]) & (red.sweep_AU <= q[1])), ('high', red.sweep_AU > q[1])]:
    red.loc[m, 'source_id'].to_csv(pre + f'_ids_sweep{tag}_{lab}.csv', index=False)
    print(f"{lab:4s}: n={m.sum():3d}  sweep {red.sweep_AU[m].min():6.1f}-{red.sweep_AU[m].max():6.1f} AU (median {red.sweep_AU[m].median():.1f})")
print('all: median sweep %.1f AU, 10-90%%: %.1f-%.1f AU' % (red.sweep_AU.median(), *red.sweep_AU.quantile([.1, .9])))
