# Webapp & data architecture notes

Short brief for the team on how we turn the model into a client-facing webapp,
how data is hosted, and one important recommendation for the HT-ATES code.

## Goal

A Streamlit webapp where a non-technical user (the client) picks a district,
sets a few assumptions, and sees the three-technology comparison — with chart
and data downloads and scenario comparison. Deployed from GitHub so every push
auto-updates the live app. The client just opens a link; no install, no Python.

## How the webapp is structured

- **`app.py`** (repo root) — the UI. A thin layer: inputs → call engine → show results.
- **`src/pipeline.py`** — the engine. `run_peak_analysis(area_code, percentile)`
  reproduces notebook 05 and returns dataframes + metrics + a figure. New
  technologies (battery, HT-ATES) plug in **here**.
- **`requirements.txt`** — slim deps (streamlit, pandas, numpy, matplotlib).
  Deliberately NOT the conda `environment.yml` (see "light/heavy split" below).
- The webapp imports our existing `src/` functions; it does not duplicate model logic.

## Data hosting: a GitHub Release + a `DATA_SOURCE` switch

Data is not committed to the repo (gitignored, and some of it is huge). The
cloud server only receives what's committed, so the app must get its data from
somewhere reachable.

- Upload the small input CSVs as a **GitHub Release** (tag `data-v1`). Each file
  gets a public URL, and pandas reads a URL directly.
- The data location is a single setting, **`DATA_SOURCE`** (environment variable):
  on a laptop it's a local folder; in the cloud it's the Release URL. Same code,
  different value. Our loaders already funnel through `read_csv_from_source`, so
  adding one "is this a URL?" branch there switches the whole project at once.

## Intermediate files in the notebook chain — make each one re-derivable

The whole pipeline passes data between notebooks as files: each notebook writes
outputs that later notebooks read. The real map:

- **01** → `cbs_buurten_2024_processed.gpkg` → read by **02, 03**
- **02** → `cbs_kwb_2024_model_inputs.csv` → read by **05, 07**
- **05** → `baseline_exceedance_profile.csv`, `hourly_demand_pv_profile.csv` → read by **06, 07, 08**
- **06 / 07** → battery + HT-ATES sizing/dispatch CSVs → read by **08**

That file-passing is fine for development (notebooks stay independent and
inspectable). But every one of those files is a point of failure: if an upstream
notebook didn't run, or failed partway, the downstream step breaks on a missing
or stale file. That is exactly the "couldn't create the processed CSV → notebook
05 won't run" problem we already hit — and the processed KWB CSV and the HT-ATES
data are just two instances of the *same* pattern.

**The principle:** don't let a step depend on a fragile or optional upstream step
having successfully run. Make each derived artifact *re-derivable*, and pick one
of two tactics based on how cheap and stable its source is:

| Derived artifact | Computed from | Source is… | Robust tactic |
|---|---|---|---|
| processed KWB table | raw `KWB_cleaned_2024.csv` | stable & cheap | **regenerate in memory** (done) |
| baseline exceedance, battery dispatch | upstream profiles | cheap | **regenerate in memory** (the webapp pipeline does this) |
| HT-ATES district params | ThermoGIS grids + `pythermogis` (private TNO) | fragile & heavy | **freeze a version-pinned CSV** (see below) |

So the KWB processed file and the HT-ATES data are the *same problem with opposite
answers*: when the source is cheap and stable you recompute on the fly; when the
source is heavy or fragile you freeze its output once. Both remove the fragile
dependency — which is the whole point.

**Already done for KWB:** `pipeline.py` rebuilds the model-input table in memory
from the raw CSV (the same `cbs_stats_loader` chain notebook 02 uses), verified
identical. The webapp needs neither the processed CSV nor the notebook sequence.

**Quick win for the notebooks themselves:** in notebook 02 the CSV is saved in the
*last* cell, *after* the GeoPackage/geometry merge. If the geometry step fails
(missing or huge `.gpkg`), the notebook crashes *before* saving the CSV — almost
certainly why the CSV sometimes wasn't created and notebook 05 then couldn't run.
Move the CSV-save to right after the table is built, before the geometry step.
One-line reorder, removes that failure mode.

## The light/heavy split — and what it means for deployment

The model has a light, cloud-friendly core and one heavy part:

- **LIGHT (runs live in the webapp, free cloud):** demand/PV/exceedance (SQ1),
  batteries (community + home — rule-based dispatch, no optimisation solver),
  economics (CAPEX/OPEX/CRF/KPIs). Pure pandas/numpy.
- **HEAVY (cannot run on free cloud):** the HT-ATES subsurface lookup. It needs
  `geopandas`, the 100–200 MB GeoPackages, and `pythermogis` — which installs
  from a **private TNO index** the cloud can't reach.

## Recommendation: decouple HT-ATES from the live TNO dependency

This is the **"freeze" tactic** from the table above, applied to the one part
with a heavy/fragile source. The ThermoGIS subsurface data is **static** (a
pinned version), so there is no reason to depend on the live TNO server or on
`pythermogis` at model runtime. Instead:

1. **Run `pythermogis` once, offline**, on the frozen ThermoGIS grids, to compute
   the per-district HT-ATES quantities (suitability, well depth, max thermal
   power, seasonal energy, COP inputs, …).
2. **Save those outputs to a small static CSV** — e.g. `htates_district_params.csv`,
   one row per buurt. Commit it / add it to the Release.
3. **The model + webapp read that CSV** and do the HT-ATES sizing + economics on
   top. At runtime we then depend on **neither the TNO server nor pythermogis** —
   only a CSV.

Two caveats so we stay correct and reproducible:

- **Snapshot pythermogis's *outputs*, don't reimplement its internals.** It
  encodes TNO's official calculation method. Keep running it offline so we stay
  faithful to that method; just freeze the results.
- **Pin and document the ThermoGIS data version** (e.g. 2.5.1). It updates
  occasionally; pinning = reproducibility, and it's a clean thing to cite.

Keep the **light downstream part** (sizing to meet the exceedance limits,
CAPEX/OPEX, KPIs) live, so the webapp stays interactive for user knobs (battery
sizes, discount rate, percentile, etc.).

## Concrete asks for the technology code (so it slots into the webapp)

- Write each technology as a **function** that takes the baseline exceedance
  profile + parameters and returns a result (a dispatch dataframe + summary
  metrics), the same shape as `run_peak_analysis`. Avoid logic that only lives
  inside a notebook cell or reads `config.SELECTED_AREA_CODE` directly.
- **Batteries:** e.g. `size_and_dispatch_battery(exceedance_df, params) -> (profile_df, summary)`.
  Pure pandas, no file writes. (This part is already cloud-ready.)
- **HT-ATES:** split into
  - `lookup_htates_params(area_code) -> dict` — the heavy part that needs
    ThermoGIS; backed by the precomputed `htates_district_params.csv`, and
  - `size_htates(exceedance_df, htates_params, assumptions) -> (profile_df, summary)`
    — the light math that can run live.
- Read inputs through `read_csv_from_source` / config paths, **not** hardcoded
  laptop paths.

## Status

- **SQ1 (peak-shaving)** is fully wired into the webapp and verified against notebook 05.
- **Batteries + HT-ATES** integrate once their code stabilises — the pure-python
  battery model first, then HT-ATES via the precomputed CSV.
