# dibvar: time variability of the 862.1 nm diffuse interstellar band in Gaia DR4 epoch spectra

[![DOI](https://zenodo.org/badge/github/1493130731.svg)](https://doi.org/10.5281/zenodo.25110671)

Code, data products and paper for:

> **S. Chawla ([ORCID 0009-0009-6806-8566](https://orcid.org/0009-0009-6806-8566)) (2026), *How constant are diffuse interstellar bands? A sub-percent limit on the time variability of
> the 862.1 nm band from Gaia DR4 epoch spectra*.** Preprint v0.2.1 ([`paper/main.pdf`](paper/main.pdf)); see [Changes](#changes) below.

Using the individual-transit Radial Velocity Spectrometer (RVS) spectra published in Gaia DR4, we measure the
per-epoch strength of the 862.1 nm diffuse interstellar band (DIB) towards 255 hot, reddened stars over 5.5 years.
The measurement is calibrated against matched unreddened stars that carry a synthetic constant DIB, and against
spectral-level injections.

| Result (95% upper limits) | Value |
|---|---|
| rms change of EW over the DR4 baseline (linear trend, injection-corrected) | **< 0.92%** |
| any slow time dependence (365-d bins, injection-corrected) | < 1.5% |
| epoch-to-epoch (interstellar part) | < 1.6% |
| fraction of sightlines changing by ≥ 17% / ≥ 35% end to end | < 4.2% / < 1.8% |
| EW of the dominant 0.1–0.5 kpc DIB-bearing cell (Gaia DR4 voxel profiles) | < 2.5% (< 3.3% if carriers are smoothly spread) |
| dependence on transverse sweep (5.9 / 10.9 / 16.0 AU terciles) | none detected |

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
8. Figures and PDF: `python scripts/make_figures.py data/work/run` and `bash paper/build.sh`

Bootstrap limits use fixed seeds; reruns reproduce the quoted numbers to within bootstrap noise.

## Data products (`results/`)
- `stars.csv`: one row per star and analysis group. `grp` is `reddened`, `reddened_SB1` (RV amplitude > 40 km/s,
  excluded from the main sample), `excluded_cool`, `control`, `control_staticDIB` (constant synthetic DIB),
  or `control_trend2pct` (2% rms injected trend). `EW0_mA` is the absolute EW of the 862.1 nm band from the
  median spectrum.
- `epoch_series.csv.gz`: per-epoch differential EW (`dEW_mA`, `err_mA`; raw fit errors before the calibrated
  rescaling) with the fitted stellar-shift (`beta`), wavelength-shift (`gam`) and LSF-width (`kap`) terms.
  Times are Gaia `obs_time_rv` (BJD − 2455197.5).
- `au/`: Gaia DR4 voxel profiles used (`ism_voxels.csv`), carrier distances (`carrier_distances.csv`: D50,
  f_dom, H) and transverse sweeps (`sweep.csv`).
- `limits/`: all limits in the paper (per-cloud, incidence, robustness, injection recovery, epoch-scatter
  diagnostic).

## Changes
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
This DOI covers all versions and always resolves to the latest release; each release also has its own version DOI
on the Zenodo record. GitHub's "Cite this repository" button gives the same reference from `CITATION.cff`.

## Licences
Code: MIT (`LICENSE`). Data products in `results/` are derived from Gaia DR4 data (© ESA/Gaia/DPAC, CC BY-SA 3.0 IGO)
and are released under CC BY-SA 4.0 (`LICENSE-DATA`). Paper text and figures: CC BY 4.0.

This work has made use of data from the European Space Agency (ESA) mission Gaia
(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC,
https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national
institutions, in particular the institutions participating in the Gaia Multilateral Agreement.
