# dibvar: time variability of the 862.1 nm diffuse interstellar band in Gaia DR4 epoch spectra

[![DOI](https://zenodo.org/badge/github/1493130731.svg)](https://doi.org/10.5281/zenodo.25110671)

Code, data products and paper for:

> **S. Chawla ([ORCID 0009-0009-6806-8566](https://orcid.org/0009-0009-6806-8566)) (2026), *How constant are diffuse interstellar bands? Limits on the time variability of
> the 862.1 nm band from Gaia DR4 epoch spectra*.** Preprint v0.5 ([`paper/main.pdf`](paper/main.pdf)); see [Changes](#changes) below.

Using the individual-transit Radial Velocity Spectrometer (RVS) spectra published in Gaia DR4, we measure the
per-epoch strength of the 862.1 nm diffuse interstellar band (DIB) towards 249 hot, reddened stars over 5.5 years.
The measurement is calibrated against matched unreddened stars that carry a synthetic constant DIB, and against
trends injected into the reddened stars' own bands.

| Result (95% upper limits, v0.5) | Value |
|---|---|
| rms linear change of the EW over the DR4 baseline, no bias subtracted (adopted) | **< 1.3%** (1.25%) |
| the same, with the measurement bias of a constant band subtracted | < 0.6–0.9% |
| raw maximum-likelihood estimate (matches the bias of a constant band) | 0.95% (2.3σ) |
| fraction of sightlines changing by > 35% / > 50% end to end | < 2.1% / < 1.7% |
| EW of the dominant distance cell (Gaia DR4 DIB maps), rms | < 3.6% (< 4.8% worst case) |
| typical transverse sweep over the baseline | ≈ 11 au (4.5–18 au) |

## Contents
```
src/dibvar/      package: epoch download (fetch), I/O, per-epoch differential fit (fit, gonogo),
                 likelihoods (likelihood, constraint)
scripts/         pipeline and analysis scripts (order below)
samples/         the analysed sample (Gaia DR4 source_id, group, matching information)
results/         per-star tables, per-epoch series, carrier distances and all limits quoted in the paper
paper/           LaTeX source (MNRAS class), figures and the compiled PDF
```

## Reproducing the paper
Requires Python ≥ 3.10 with the packages in `requirements.txt`. The Gaia archive must be reachable.
```bash
pip install -r requirements.txt
export PYTHONPATH=src
```
1. Parent sample: run `scripts/query_parent.adql` in the Gaia archive (async TAP) and save it as `data/hot_bright.csv`.
   `scripts/select_weighted.py` documents the information-weighted selection; the exact analysed sample is
   `samples/gonogo_all.csv`, the union of the random pilot (`samples/gonogo_sample.csv`, of which the first 361
   stars were downloaded) and the information-ranked sample (`samples/gonogo_v2_sample.csv`, 600 reddened stars and
   300 matched controls). Stars that were never downloaded drop out at step 3; the sample flow is Table 1 of the paper.
2. Epoch spectra (about 1.2 MB per star, resumable):
   `python -m dibvar.fetch samples/gonogo_all.csv data/raw --chunk 8 --workers 6`
3. Per-epoch fits, static-DIB null and injections:
   `python scripts/run_gonogo.py samples/gonogo_all.csv data/raw data/work/run`
4. Headline limit: `python scripts/slow_constraint.py data/work/run 1 A`
5. Carrier distances and sweeps: run the query printed by `scripts/query_voxels.py data/work/run`, save it as
   `data/ism_voxels.csv`, then `scripts/au_sweep.py`, `scripts/cloud_distance.py`, and
   `scripts/au_sweep.py data/work/run 0.5 data/work/run_clouddist.csv`
6. Per-cloud and incidence limits: `scripts/cloud_constraint.py`, `scripts/incidence.py`
7. Robustness: `scripts/robustness.py`, `scripts/robustness2.py`, `scripts/robustness3.py`, `scripts/null_split.py`
   (calibration of the statistic on null-vs-null splits), `scripts/fdom_bias.py`, `scripts/white_diag.py`,
   `scripts/injection_scan.py`
   (extra injections: `EXTRA_INJ=0.01,0.05` / `EXTRA_STEP=0.02,0.05` `ONLY_CONTROLS=1` with `run_gonogo.py`)
8. Figures and PDF: `python scripts/make_figures.py data/work/run`, `python scripts/fig_incidence.py` and
   `bash paper/build.sh`

### v0.5 analysis (the numbers in the current paper)
The scripts below take the run prefix as their argument. Several of them derive the names of auxiliary runs
from the string `lk3`, so name the run of step 3 `data/work/lk3`. Run them from the repository root.
1. Injections on the raw spectra (real-band trends in each reddened star; static nulls at 100–450 mÅ):
   `python scripts/injection_v04.py data/work/lk3 data/raw`, then `python scripts/analyse_v04.py data/work/lk3`
   (→ `results/v05/injection_v04_*.csv`).
2. Map-quality variant: link `lk3_stars.csv`, `lk3_series.npy`, `lk3_sweep.csv` and `lk3_sweep_dr4.csv` to the
   same names with prefix `lk3f1`, then `python scripts/cloud_distance.py data/work/lk3f1 1`.
3. Sweep at the dominant cell: `python scripts/make_dom_run.py data/work/lk3`, then
   `python scripts/au_sweep.py data/work/lk3dom 0.5 data/work/lk3dom_clouddist.csv`.
4. Main limits, incidence, per-cell limits and per-star table: `python scripts/headline_v05.py data/work/lk3`
   (→ `results/v05/headline_v05.txt`, `incidence_v05.csv`, `results/per_star_v05.csv`). It runs the
   preamble of `headline_v04.py`.
5. Per-star significances: `python scripts/zcounts_v05.py data/work/lk3`. Sample checks:
   `python scripts/checks_v04.py data/work/lk3`. Profile likelihood: `python scripts/profile_likelihood.py data/work/lk3`.
6. Figure 4 of the paper: `python scripts/fig_incidence.py`.

Bootstrap limits use fixed seeds; reruns reproduce the quoted numbers to within bootstrap noise.

## Data products (`results/`)
- `per_star_v05.csv`: one row per reddened star of the v0.5 analysis (255, with the six excluded for anomalous
  EWs flagged in `excluded_anomalous_EW`). Columns: magnitude, temperature, reddening, EW (corrected for the
  stellar contribution), the DR4 map EW, band centre, epochs, fitted end-to-end change and its error, share of
  the Fisher information, D50, f_dom and the swept scales at D50 and at the dominant cell.
- `v05/`: all numbers of the v0.5 paper. `headline_v05.txt` (population limits, coverage, incidence, per-cell
  limits), `incidence_v05.csv` (Table 2 and Fig. 4), `zcounts_v05.txt`, `injection_v04_*.csv` (recovery and
  null bias versus band strength), `checks_v04.txt`, `cells_v04.txt`, `profile_likelihood.txt`,
  `carrier_distances.csv` and the sweeps at D50 and D_dom.
- `stars.csv`: one row per star and analysis group. `grp` is `reddened`, `reddened_SB1` (RV amplitude > 40 km/s,
  excluded from the main sample), `excluded_cool`, `control`, `control_staticDIB` (constant synthetic DIB),
  or `control_trend2pct` (2% rms injected trend). `EW0_mA` is the absolute EW of the 862.1 nm band from the
  median spectrum.
- `epoch_series.csv.gz`: per-epoch differential EW (`dEW_mA`, `err_mA`; raw fit errors before the calibrated
  rescaling) with the fitted stellar-shift (`beta`), wavelength-shift (`gam`) and LSF-width (`kap`) terms.
  Times are Gaia `obs_time_rv` (BJD − 2455197.5).
- `au/`: Gaia DR4 voxel profiles used (`ism_voxels.csv`), carrier distances (`carrier_distances.csv`: D50,
  f_dom, H) and transverse sweeps (`sweep.csv`).
- `limits/`: the v0.2 limits (per-cloud, incidence, robustness, injection recovery, epoch-scatter diagnostic).
  The robustness tests in Appendix B of the paper still use these.

## Changes
**v0.5 (14 Dec 2026, unreleased).** Two further review rounds; the main limit is now quoted
conservatively.
- Upper limits use a Neyman construction; in simulations they cover the true value in 93–94% of cases.
- The noise scale from the static null is capped at 1, so the errors are never inflated.
- The main limit is now quoted without subtracting the measurement bias: < 1.3% (was < 0.92% with the bias
  subtracted). The raw 0.95% (2.3σ) excess is reported; it matches the bias of a constant band.
- The bias of a constant band was found to be additive (14–16 mÅ² for bands of 100–450 mÅ), not fractional.
- Six stars with implausibly strong bands for their reddening are excluded (249 stars remain).
- Recovery is measured by injecting trends into each reddened star's own band.
- Incidence limits are given with and without subtracting the bias.
- Per-cell limits are computed for the cell holding the largest share of the band and for independent cells.
- New title. The introduction's literature summaries were checked against the papers. The figure of limits
  versus swept scale was dropped.

**v0.2.1 (12 Dec 2026, unreleased).** Added the citation to Seabroke et al. 2026 (DR4 RVS deblending) and the
author ORCID (paper, `CITATION.cff`). Added an AI-use statement to the Acknowledgements; the
paper is formatted for submission to MNRAS.

**v0.2.0 (12 Dec 2026).** Internal referee round; the headline limit is unchanged (< 0.92%).
- Corrected the sample-flow description: 1046 stars were downloaded, not 1491. Added a sample-flow table and
  documented that the detection cut also required the 864.8 nm band. Removing that requirement gives 0.89%.
- New checks:
  - The statistic is calibrated on null-vs-null splits: mean significance 0.12, sd 1.04, 7/100 false positives.
  - Visit-averaged epochs give 0.93%; the ranked sample alone gives 0.94%; dropping the first 4 months gives 1.13%.
  - Isotonic f_dom bias: at worst the per-cell limits loosen by 35%.
  - Parallax precision: median ϖ/σ = 41.
- All quoted limits are now injection-corrected, each with its own injection run where one was made.
- The epoch-to-epoch bound is now quoted under the physical constraint B ≥ 0 (< 1.6%).
- Fig. 2 time axis relabelled (BJD − 2400000.5). Abstract rewritten.

**v0.1.0 (11 Dec 2026).** First release.

## Citing
Please cite the archived release and Gaia DR4:

> Chawla, S. (2026). *dibvar: time variability of the 862.1 nm diffuse interstellar band in Gaia DR4 epoch spectra*.
> Zenodo. https://doi.org/10.5281/zenodo.25110671

BibTeX:
```bibtex
@software{chawla_dibvar_2026,
  author    = {Chawla, Sehaj},
  title     = {dibvar: time variability of the 862.1 nm diffuse interstellar band in Gaia DR4 epoch spectra},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25110671},
  url       = {https://doi.org/10.5281/zenodo.25110671}
}
```
This DOI covers all versions and always resolves to the latest release. Each release also has its own version DOI
on the Zenodo record; v0.5.0 is [10.5281/zenodo.25212283](https://doi.org/10.5281/zenodo.25212283). GitHub's "Cite this repository" button gives the same reference from `CITATION.cff`.

## Licences
Code: MIT (`LICENSE`). Data products in `results/` are derived from Gaia DR4 data (© ESA/Gaia/DPAC, CC BY-SA 3.0 IGO)
and are released under CC BY-SA 4.0 (`LICENSE-DATA`). Paper text and figures: CC BY 4.0.

This work has made use of data from the European Space Agency (ESA) mission Gaia
(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC,
https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national
institutions, in particular the institutions participating in the Gaia Multilateral Agreement.
