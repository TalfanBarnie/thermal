# Thermal anomaly monitoring over Iceland from Meteosat — design specification

Status: draft v0.1, 2026-11-06. This document is the agreed design for the
`thermal` project. Items marked **[verify]** are assumptions about external
services or data that must be checked during the first milestone.

## 1. Goal

Detect and quantify volcanic thermal anomalies over Iceland, with the
Reykjanes peninsula as the first target, from geostationary imagery:

- Meteosat Second Generation (MSG) SEVIRI, both the 0° full disk service
  (15 min) and the Rapid Scan Service (RSS, 5 min, from 9.5°E).
- Meteosat Third Generation (MTG) FCI (10 min, from 0°).

The system has two parts:

1. A **backend** that runs in a GitHub Action: fetches region cutouts from the
   EUMETSAT Data Store, applies a pre-trained background model for the
   mid-infrared (MIR, 3.9 µm) channel, computes residual (anomaly) images and
   region statistics, and writes everything to a Backblaze B2 bucket.
2. A **single page web app** on GitHub Pages that reads from the bucket and
   shows the anomaly time series; clicking a point shows the images for that
   time.

A third, offline component is an **analysis package** that fits a Bayesian
effusion rate model to the anomaly time series of past eruptions (section 9).
It never runs in the Action.

### Non-goals for v1

- Cloud correction. The cloud mask is stored but not used.
- Plume scattering / vertical profiling. Residual images are stored so this
  can be done later.
- Low latency. Data Store latency (15 to 30 min) plus hourly scheduling is
  accepted. EUMETCast reception is a future input.

## 2. Core method

The MIR channel responds to sub-pixel hot sources far more strongly than the
thermal infrared (TIR) channels, so a model that predicts the MIR radiance of a
*non-volcanic* scene from the other channels and the geometry gives a
background estimate, and the observed-minus-predicted residual is the thermal
anomaly.

Earlier design iterations used a per-image "donut and hole" regression. That
has been replaced by **one model per satellite, trained once on archive
images from non-eruption periods, covering the whole of Iceland**, with
position and solar geometry as inputs. Consequences:

- No per-image training in the Action; inference only.
- Location-specific baselines (geothermal fields, terrain, coast) are learned.
- Twilight needs no special case: solar zenith angle is a continuous input.
- Any Icelandic volcano is monitored, not only Reykjanes.
- Correctness depends entirely on the eruption exclusion calendar (section 5).

Cloud is ignored in v1. Eruptions are often visible through cloud, and the
extremely oblique view projects emission scattered at height in the plume
onto the ground as a line of anomalies extending away from the sub-satellite
point. The monitoring region must contain that projection (section 4).

## 3. Data sources

All data comes from the EUMETSAT Data Store via the `eumdac` Python client,
using the **Data Tailor web service** to cut a region so that only a few MB
per timestamp are downloaded. The Data Tailor request must keep the **native
geostationary projection** (no reprojection), so that sub-pixel hot spots are
not smeared and the plume stack geometry is preserved. **[verify]** that the
Data Tailor accepts a region cut without a projection change for each
collection, and what the output netCDF contains (projection coordinates vs
lat/lon arrays).

| Source | Collection id **[verify]** | Cadence | Sub-satellite lon | Channels used |
|---|---|---|---|---|
| MSG 0° full disk, level 1.5 | `EO:EUM:DAT:MSG:HRSEVIRI` | 15 min | 0° | VIS0.6 VIS0.8 NIR1.6 IR3.9 WV6.2 WV7.3 IR8.7 IR9.7 IR10.8 IR12.0 |
| MSG RSS, level 1.5 | `EO:EUM:DAT:MSG:MSG15-RSS` | 5 min | 9.5° E | same |
| MSG cloud mask (0°) | `EO:EUM:DAT:MSG:CLM` | 15 min | 0° | cloud mask |
| MSG cloud mask (RSS) | `EO:EUM:DAT:MSG:RSS-CLM` | 5 min | 9.5° E | cloud mask |
| MTG FCI level 1c FDHSI | `EO:EUM:DAT:0662` | 10 min | 0° | all 16 |
| MTG FCI level 1c HRFI | `EO:EUM:DAT:0665` | 10 min | 0° | VIS0.6 NIR2.2 IR3.8 IR10.5 at high res |
| MTG FCI cloud mask | **[verify]** | 10 min | 0° | cloud mask |

Notes:

- The HRV channel is excluded (different grid, daytime only).
- Data *sources* are keyed by slot/service (`msg-0deg`, `msg-rss`,
  `mtg-0deg`) in `config/satellites.yaml`. The platform occupying a slot
  changes over the archive (M1 found Meteosat-10/MSG3 serving 0° in March
  2024), so the platform is read from each product's metadata and stored
  with the data rather than fixed in config. Background models are trained
  per (source, platform) pair, e.g. `msg-0deg/MSG3`.
- Raw cutouts are kept permanently in the private bucket (section 9), because
  re-ordering from the Data Tailor is slow and quota-limited.

### Data Tailor usage

- One customisation per product (image) and per cloud mask product.
- Output format netCDF4, native projection, region of interest = the Iceland
  box in section 4. **[verify]** exact `eumdac.tailor_models.Chain` fields.
- The web service has concurrency and daily volume quotas **[verify]**; the
  client must poll, retry on failure, and respect a configurable concurrency
  limit. Backfill runs as a long-running batch over days, with resumable
  state, not as a single Action run.

## 4. Regions

All regions are defined in `config/regions.yaml` in WGS84 lat/lon and
applied to the native grid by point-in-polygon on pixel centres.

### Iceland box (fetch, training and inference region)

Bounding box of Iceland buffered by 20 km. Initial values, to be tuned:

| Edge | Value |
|---|---|
| North | 66.8° N |
| South | 63.1° N |
| West | 25.0° W |
| East | 13.0° W |

Every pixel in this box is a training sample (non-eruption images) and every
pixel gets a residual at inference. The 20 km buffer also covers the plume
stack projection: at ~70° viewing zenith the ground shift is ~2.7 km per km
of plume height, towards the sub-satellite point.

### Monitoring regions (time series summaries)

A monitoring region is a polygon over which residual statistics are
aggregated into one time series. Regions are per satellite slot because the
plume projection azimuth depends on the sub-satellite point (about SSE from
Reykjanes for 0°, further east for 9.5°E).

Initial regions:

- `reykjanes`: the peninsula west of about 21.5°W, extended ~30 km
  towards the sub-satellite point over the sea. To be tuned by inspecting
  residual images from a known eruption.
- Later: `grimsvotn`, `bardarbunga`, `askja`, `hekla`, `katla`, each a
  simple box with the same extension rule.

## 5. Eruption exclusion calendar

File: `data/eruptions.csv`, columns `volcano, start_date, end_date, source,
notes`. Compiled (M2) from the Global Volcanism Program eruption web service
and Wikipedia wikitext fetched by `scripts/scrape_eruptions.py` in the
`scrape eruption tables` workflow, then hand-curated and committed. Each
Sundhnúkur fissure eruption is its own row; a few end dates are marked
"verify" in the notes, which the 30 day buffer makes immaterial for training. Must cover at least Eyjafjallajökull 2010, Grímsvötn 2011,
Holuhraun 2014–2015, Fagradalsfjall 2021, 2022, Litli-Hrútur 2023, and every
Sundhnúkur event from December 2023 onwards. The `end_date` of an ongoing
eruption is empty and treated as "today".

**Exclusion rule:** an image is excluded from training if its timestamp lies
in `[00:00 UTC on start_date, end_date + 30 days]` for any row. The 30 day
cooling tail is deliberately generous; the MIR anomaly of cooling lava decays
much faster, and the tail may be shortened once the cooling behaviour has
been examined.

The same file is the ground truth for validation (onset detection) and
defines the eruption windows for the effusion model.

## 6. Background model

### Samples

- Training images: for each satellite key, sample `N_train` (~1000)
  timestamps from the archive, stratified uniformly over calendar month and
  hour of day, excluding the calendar windows. Hold out whole days (not
  pixels) for validation: group k-fold by date.
- Each pixel in the Iceland box of each image is one sample. Pixels flagged
  invalid (space, missing line, saturated in any channel) are dropped.

### Features and target

| Feature | Note |
|---|---|
| All channels except IR3.9 and HRV | calibrated radiance; brightness temperature for IR channels as an additional derived input |
| Solar zenith angle | computed per pixel from a NOAA-style solar position routine in numpy |
| Relative azimuth (solar azimuth minus satellite azimuth) | captures forward-scatter and shadowing geometry |
| Latitude, longitude | location-specific baseline; viewing geometry is implied |
| Day of year (as sin, cos) | snow cover season |

Target: IR3.9 **radiance** (not brightness temperature), because the
anomaly in radiance units is additive and feeds the effusion model directly.
Inputs and target are standardised with statistics stored with the model.

### Candidate models

Both are trained on the identical sample set and compared:

1. Ridge regression on polynomial features (degree 2–3) — deterministic,
   fast, baseline.
2. Small multilayer perceptron (3–4 hidden layers, ~64–128 units, GELU)
   trained with PyTorch on CPU.

Both predict **mean and log-variance** (heteroscedastic Gaussian negative
log-likelihood loss for the MLP; for ridge, a second ridge fit on the
squared residuals), so inference yields a z-score as well as a residual.

### Evaluation

- Held-out residual histogram and standard deviation on non-eruption days,
  by solar zenith bin and by month, compared with the channel's noise
  equivalent temperature.
- Spatial residual maps averaged over held-out days (reveals learned or
  missed location effects).
- Detection check: residual time series over `reykjanes` for one known
  eruption, which is strictly out of training by construction.

### Model artefact

Exported to numpy `.npz` (weights, biases, activation name, feature list,
standardisation stats, metadata) so the Action's inference needs only numpy.
Stored at `models/<satellite_key>/<model_id>.npz` in the bucket with a
`latest.json` pointer. Training code may depend on torch and scikit-learn;
runtime code must not.

## 7. Anomaly products

Per timestamp and satellite key, computed in the Action:

- `residual`: observed minus predicted IR3.9 radiance, Iceland box, float32.
- `zscore`: residual divided by predicted standard deviation.
- `flags`: per pixel: saturated IR3.9, invalid, cloud (from the cloud mask
  product, stored but unused in v1).
- PNG renderings (fixed colour scales) of IR3.9 observed, IR3.9 predicted,
  residual, IR10.8, VIS0.6 (day only), cloud mask. Rendered in Python so
  the web app only displays images.

Per timestamp and monitoring region, appended to the time series:

| Field | Meaning |
|---|---|
| `time` | ISO 8601 UTC nominal image time |
| `sat` | satellite key |
| `region` | region name |
| `sum_pos` | sum of positive residual radiance over the region (primary statistic; integrates the plume stack) |
| `max` | maximum residual |
| `n_above` | number of pixels with z-score above a configured threshold |
| `vrp_w` | volcanic radiative power via the MIR method (Wooster et al. 2003): constant × pixel area × excess radiance, summed; unit conversion from SEVIRI radiance units **[verify]** |
| `n_sat` | saturated IR3.9 pixel count in region |
| `n_cloud` | cloudy pixel count in region (from cloud mask) |
| `n_valid` | valid pixel count |
| `sza_mean` | mean solar zenith angle over region |

Saturation of IR3.9 is tracked explicitly: SEVIRI saturates near 335 K, FCI
IR3.8 much higher **[verify]**, and the effusion model treats saturated
samples as upper-censored.

## 8. Backend pipeline and operations

### Package layout

```
thermal/                     Python package (runtime, numpy-only inference)
  config.py                  loads config/*.yaml, env vars, secrets
  datastore.py               eumdac search, Data Tailor customisation, download, retries
  geo.py                     native-grid geolocation (pyproj geos), pixel area, solar angles
  regions.py                 polygons -> pixel masks on a given grid
  features.py                feature matrix from a cutout (shared by training and inference)
  model.py                   load .npz, predict mean/variance
  anomaly.py                 residuals, flags, region statistics
  render.py                  PNG rendering
  storage.py                 B2 (S3 API via boto3): private and public buckets, state file, time series append
  pipeline.py                process one timestamp end to end; catch-up loop
  cli.py                     `thermal fetch|process|backfill|sample|train|evaluate`
training/                    torch/sklearn training and evaluation (separate extra)
analysis/                    effusion rate model (Stan), notebooks, separate extra
web/                         static single page app
config/                      regions.yaml, satellites.yaml, pipeline.yaml
data/                        eruptions.csv, lava volumes csv
.github/workflows/           live.yml (hourly), backfill.yml (dispatch), train.yml (dispatch)
docs/                        this spec, runbooks
tests/
```

Runtime dependencies: `eumdac`, `numpy`, `xarray`, `netCDF4`, `pyproj`,
`boto3`, `shapely` (point in polygon), `Pillow`, `pyyaml`. No satpy, dask or
torch at runtime.

### Live workflow (`live.yml`)

- Cron hourly. Also `workflow_dispatch`.
- Reads `state/<sat>.json` from the bucket (last processed timestamp).
- Searches the Data Store for products since then (bounded, e.g. max 24 h).
- For each new timestamp: Data Tailor cutout (image and cloud mask) →
  store raw → features → predict → anomaly products → store → append to the
  time series → update state. Each timestamp is idempotent: existing outputs
  are skipped unless `--force`.
- Finishes by rewriting `index.json` for the web app.
- Failures on a single timestamp are logged and skipped; state only advances
  past a timestamp once it has succeeded or has failed `max_attempts` times.

Note: scheduled Actions can be delayed and are disabled after 60 days without
repository activity on public repos; the catch-up logic handles both.

### Backfill workflow (`backfill.yml`)

`workflow_dispatch` with inputs: satellite key, start, end, cadence (e.g.
`1h`), mode (`raw-only` or `full`). Writes resumable progress to the bucket
so repeated dispatches continue where the previous run stopped. Used for the
training sample (cadence `sample`, driven by the stratified sampler) and for
the eruption validation periods (hourly). Both run within the 6 h job limit
and are re-dispatched as needed.

### Training workflow (`train.yml`)

`workflow_dispatch`; downloads the sampled raw cutouts, trains both
candidates, writes the evaluation report to `reports/` in the bucket and the
`.npz` artefacts to `models/`. Training may also be run locally.

## 9. Bucket layout and data licensing

The EUMETSAT terms of use prohibit redistribution of the original numerical
data. The project therefore uses **two Backblaze B2 buckets**:

- **Private bucket**: everything that is, or could be used to reconstruct,
  EUMETSAT data, plus internal pipeline state. Read and written only by the
  Action (and by the maintainer for training and analysis). Raw cutouts are
  never committed to the repository and never printed to Action logs.
- **Public bucket**: exactly the set of derived files the web app reads,
  nothing else. Public read, CORS enabled for the GitHub Pages origin.

Observed-channel quicklook PNGs in the public bucket are colour-mapped,
8-bit, fixed-scale renderings with a visible attribution line, not
recoverable as numerical data. **[verify]** against the exact licence text
that such quicklooks and the derived statistics are permitted; if in doubt,
drop the observed-channel quicklooks from the public bucket and show only
derived images.

### Private bucket

```
raw/<sat>/<YYYY>/<MM>/<DD>/<YYYYMMDDTHHMMSS>_l15.nc      Data Tailor image cutout
raw/<sat>/<YYYY>/<MM>/<DD>/<YYYYMMDDTHHMMSS>_clm.nc      cloud mask cutout
products/<sat>/<YYYY>/<MM>/<DD>/<YYYYMMDDTHHMMSS>/residual.npz   residual, zscore, flags
models/<sat>/<model_id>.npz, models/<sat>/latest.json
reports/<sat>/<model_id>/...                               evaluation outputs
timeseries/<sat>/<region>.parquet                         compacted series for analysis
state/<sat>.json                                           live pipeline state
state/backfill/<job_id>.json                               backfill progress
```

### Public bucket

```
products/<sat>/<YYYY>/<MM>/<DD>/<YYYYMMDDTHHMMSS>/{ir39,ir39_pred,residual,ir108,vis06,clm}.png
timeseries/<sat>/<region>/<YYYY>-<MM>.jsonl               one JSON object per line
index.json                                                 satellites, regions, time ranges, model ids
```

Because B2 objects are immutable, the "append" to a time series shard is a
read-modify-write of the per-month file. **[decide]** shard granularity once
volumes are known.

### Secrets and variables

Each bucket has its own application key restricted to that bucket, so a
leaked public-bucket key cannot read raw data.

Repository secrets:

- `EUMETSAT_CONSUMER_KEY`, `EUMETSAT_CONSUMER_SECRET`
- `B2_PRIVATE_KEY_ID`, `B2_PRIVATE_APPLICATION_KEY`
- `B2_PUBLIC_KEY_ID`, `B2_PUBLIC_APPLICATION_KEY`

Repository variables:

- `B2_PRIVATE_BUCKET`, `B2_PUBLIC_BUCKET`
- `B2_ENDPOINT` (S3 regional endpoint hostname, shared by both buckets)
- `B2_PUBLIC_URL` (base URL the web app reads from)

## 10. Web app

Static `web/index.html` plus one JS and one CSS file, hosted from GitHub
Pages via a `pages.yml` workflow. No build step.

- Loads `index.json`, then the time series shards for the selected
  satellite, region and date range.
- Time series plot (uPlot; Plotly is the fallback if interaction needs grow)
  with selectable statistic (`sum_pos`, `max`, `n_above`, `vrp_w`), night
  shading from `sza_mean`, markers for saturated samples, cloud fraction as a
  faint secondary trace, and eruption windows from `eruptions.csv` as shaded
  bands.
- Clicking a point loads the PNGs for that timestamp into an image panel
  (observed, predicted, residual, IR10.8, VIS0.6, cloud mask) with
  previous/next buttons stepping through time.
- URL state (satellite, region, range, selected time) so views can be shared.

## 11. Analysis: effusion rate model

Offline, in `analysis/`, Stan via `cmdstanpy`. Inputs: the anomaly time
series for each eruption window, lava volume measurements from
photogrammetric surveys (`data/lava_volumes.csv`: eruption, survey time,
cumulative volume, uncertainty, source), and the per-sample covariates
(`n_cloud`, `n_sat`, `sza_mean`).

Model sketch, fitted jointly across eruptions:

- Effusion rate `q(t) >= 0` on a regular grid (hourly) per eruption:
  `log q(t) = m(t) + f(t)`, where `m(t)` is a parametric mean (exponential
  decay from onset to a plateau, capturing the characteristic Reykjanes
  shape) and `f(t)` is a Gaussian process approximated with Hilbert space
  basis functions (fast, analytic in Stan).
- Cumulative volume `V(t)` by trapezoidal integration of `q` on the grid;
  survey volumes enter as Gaussian observations of `V(t_survey)`.
- Latent anomaly `a(t) = c * (k ⊛ q)(t)`: effusion rate convolved with a
  non-negative cooling kernel `k` defined on log-spaced lag bins spanning
  15 min to ~30 days (compare with a two-exponential kernel). `c` and `k`
  are shared across eruptions in the first iteration; hierarchical (partially
  pooled) per-eruption parameters with hyperpriors are the second iteration
  if pooling fits poorly.
- Observation model: observed statistic `y(t) <= a(t)` in expectation.
  One-sided noise anchored so that the best observations equal the latent
  value (cloud and terrain only reduce the signal), with the noise scale a
  function of `n_cloud` and `sza_mean`. Saturated samples are upper-censored
  (Tobit likelihood).

Outputs: posterior effusion rate curves per eruption, the shared
radiance-to-effusion coefficient, and the cooling kernel.

### Parked design notes (2026-11-08, to revisit after the eruption backfill)

Recorded from discussion so they are not lost; none of this is scheduled.

- **SO2 plume in the predictors (observed 2026-11-28).** On the RSS image of
  2024-11-21 03:05 (Sundhnúkur 7, night) the IR3.9 residual shows a weak
  positive streak running south-west from the fissure. `thermal composites`
  (workflow `composites.yml`; Ash RGB, BT10.8 - BT8.7 and its change against
  the same time the previous night) shows a matching SO2 plume: BT10.8 - BT8.7
  rises by up to about 6 to 8 K along it (box south of the vent: mean 4.2 K
  before onset, 6.1 K at 03:05, maximum 12.4 K), already visible at 01:00.
  No ash signal (BT12.0 - BT10.8 stays negative), little at 7.3 um (low plume,
  water vapour opaque). SO2 absorption lowers BT8.7, a model predictor, so the
  model predicts too little IR3.9 there and the residual goes positive: a
  concrete case of anomalies leaking into the predictors. Options: flag
  pixels whose BT10.8 - BT8.7 exceeds its local background by > 2 K as
  plume-affected; retrain without 8.7 (and 7.3) and compare the error cost;
  publish an SO2 index (summed BT10.8 - BT8.7 excess) as a series of its own.
  Note the clear-sky BT10.8 - BT8.7 is about 4 K at these view angles, so the
  standard Ash RGB green is nearly saturated and the plume shows better as a
  difference from a quiet reference.

- **Daytime model error** is mostly reflected sunlight at 3.9 µm, which
  depends on cloud droplet size and phase and on snow grain size, none of
  which the other channels determine. Candidate improvements, in order:
  give the model the emission term `B_3.9(T_10.8)` explicitly; add
  normalised reflectances and a cos(sza)-scaled 3.9 µm solar term; add
  scattering and glint angles; train on clear pixels only. Diagnose first by
  splitting the daytime residual by cloud mask class, snow index and
  scattering angle (the stored residuals and masks suffice).
- **Multi-channel anomalies.** For a 1000 K component the 10.8 µm anomaly
  passes about 2 K at a hot fraction of 0.001, where 3.9 µm has already
  saturated; night-time 1.6 µm responds only above about 800 K and has a
  near-zero background. Plan: 10.8 µm (and night 1.6 µm) as extra model
  targets or a contextual ring background, then a per-pixel Planck-mixture
  (Dozier) fit for hot area, temperature and radiant power, replacing the
  fixed MIR constant. Independent component analysis was considered and
  rejected: the lava endmember is a family of Planck curves, not a spectrum.
- **Architecture.** Keep the background-prediction formulation. Possible
  upgrades: a small convolutional multi-target background model (spatial
  context, inpainting with channel masking); a physics-based decoder with
  per-pixel latents (background T, hot fraction, hot T, reflectance) through
  Planck plus the point spread function, trained with a sparsity prior.
- **Area-age effusion model.** Radiance in channel λ is the emplacement
  rate convolved with an effective kernel
  `k_λ(a) = S(a) [B_λ(T(a)) − B_λ(T_bg)]` (survival times Planck of the
  cooling curve). Three channels probe three age windows and their ratios
  fix `T(a)` independently of area. Post-eruption decay tails are the kernel
  calibration data. Hierarchical Stan model over eruptions; saturation as
  censoring, cloud as missing, background variance in the likelihood; the
  dated photogrammetric volumes (Fagradalsfjall 2021 especially) break the
  degeneracy between emplacement rate and kernel. A PINN is not the right
  tool; a grey-box model with a learned closure for the exposed-hot
  fraction is.
- **Sub-pixel localisation.** The footprint at Reykjanes is about 3 km
  east–west and 9–10 km north–south, so centroiding resolves the east/west
  side of the Sundhnúkur drainage divide well. Forward model: fissure
  segment (start, end along the crater row, discretised and marginalised in
  Stan), a topography-filling flow model (MOLASSES or priority-flood fill
  with a residual thickness; planform a function of cumulative volume only)
  giving inundation order, then cell ages, kernel radiances and the point
  spread function. Nuisances: per-image geolocation offset, spread width,
  emissivity and transmission, cooling and closure parameters. Needs the
  pre-eruption DEM for each episode and the 15 minute cadence for the first
  day of each Sundhnúkur episode (add to the fetch list later). Published
  lava outlines per episode are the ground truth.

## 12. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Skeleton | package, config, CLI stubs, tests, CI lint; B2 and Data Store credentials smoke-tested from an Action |
| M1 | One cutout | `thermal fetch` retrieves one `msg11-0deg` image and cloud mask via Data Tailor in native projection, geolocates it, and stores it in `raw/` |
| M2 | Calendar and sampler | `eruptions.csv` curated; stratified sampler; backfill workflow collects the training sample |
| M3 | Model | both candidates trained; evaluation report; `.npz` in `models/`; residual noise on held-out nights documented |
| M4 | Products and live run | anomaly products, region statistics, time series; hourly Action running end to end |
| M5 | Web app | time series and image browsing live on GitHub Pages |
| M6 | Eruption backfill | hourly products for all Reykjanes eruptions 2021 to 2024; onset detection compared with the calendar |
| M7 | RSS and FCI | second and third satellite keys through the same pipeline |
| M8 | Effusion model | Stan model fitted to the M6 series with lava volume data |

M1 is the first thing to build because it resolves most of the **[verify]**
items.

## 13. Milestone M1 findings (2026-11-06)

First cutout: `msg-0deg`, nominal time 2024-03-16T22:00Z (night, Sundhnúkur
eruption in progress). Resolved items:

- **Platform**: the 0° collection served Meteosat-10 (`MSG3`) in March 2024,
  not Meteosat-11. Sources are therefore keyed by slot and the platform is
  recorded from product metadata (section 3).
- **Data Tailor region**: `RegionOfInterest(NSWE=[N, S, W, E])` must be a
  list of four numbers; a comma string is rejected.
- **Projection**: with no `projection` in the chain the output stays on the
  native geostationary grid, with a CF `geostationary` grid mapping variable
  and `x`/`y` projection coordinates in metres (GRS80 ellipsoid, height
  35 785 831 m, sweep `y`). Pixel spacing is ~2993 m by ~2997 m in projection
  units; the ground footprint over Iceland is ~42 km² median.
- **Cutout size**: 45 rows by 199 columns, 0.43 MB for the image and 0.06 MB
  for the cloud mask. Pixels outside the lat/lon box but inside its
  projection-space bounding box are NaN (about 38%).
- **Grid identity**: the cloud mask cutout has exactly the same
  `GeoTransform` and shape as the image cutout, so no resampling is needed.
- **Variables**: image channels are `channel_1` to `channel_11` in SEVIRI
  band order (VIS0.6, VIS0.8, NIR1.6, IR3.9, WV6.2, WV7.3, IR8.7, IR9.7,
  IR10.8, IR12.0, IR13.4); HRV is excluded by the Data Tailor. Values are
  calibrated radiances (offset/slope in the `chNN_cal` global attributes).
  The cloud mask variable is `cloud_mask` with values 0 to 2 (MSG CLM
  convention: 0 clear over water, 1 clear over land, 2 cloud; 3/no data
  appears as NaN **[verify]**).
- **Timing**: 106 s for the image customisation and 45 s for the cloud
  mask, including queueing and download; ~2.5 min per timestamp sequentially.
  Data Tailor workspace quota is 20 GB; customisations are deleted after
  download.
- **Idempotency**: `thermal fetch` now reuses a cutout already in the
  private bucket instead of re-running the Data Tailor.
- **Signal check**: the IR3.9 quicklook shows one isolated bright pixel
  cluster at the Reykjanes peninsula, absent from IR10.8, with the rest of
  the scene cloud-covered. The eruption is detectable through cloud in a
  single raw channel, before any modelling.
- **Cloud mask (resolved in M2)**: a daytime scene (2023-07-12T13:00Z)
  shows all three classes (0 clear sea, 1 clear land, 2 cloud) and the
  footprint check (`inspect.footprint_check`) confirms the finite pixels of
  both cutouts span the same lat/lon box, so the grids agree. The cloud mask
  simply has no data in a band along the north-west edge of the box (49% vs
  62% finite), consistent with a satellite zenith angle limit in the cloud
  mask product. Class 3 / no data is encoded as NaN.

## 14. Milestone M2 findings (2026-11-06)

- **Platform history** of the 0° slot (from EUMETSAT, OSI SAF and NOAA
  notices; `data/platform_history.csv`): Meteosat-8 2004 to 2007, Meteosat-9
  2007 to 21 Jan 2013, Meteosat-10 to 20 Feb 2018, Meteosat-11 to 21 Mar
  2023, Meteosat-10 since. Fagradalsfjall 2021 and 2022 were imaged by
  Meteosat-11 (`msg-0deg/MSG4`); Litli-Hrútur 2023 and every Sundhnúkur
  eruption by Meteosat-10 (`msg-0deg/MSG3`). Two models cover the validation
  eruptions.
- **Training samples** (`data/samples/`): 1000 timestamps each for the
  MSG3 era (2023-03-22 onwards) and the MSG4 era (2018-02-21 to
  2023-03-20), stratified over month and hour, eruption windows excluded
  with the 30 day buffer. The 2013 to 2018 Meteosat-10 era is a reserve
  source of extra MSG3 training data if needed.
- **Data Tailor throughput and cap**: the account allows 3 queued+running
  customisations in total across all jobs ("exceeding your maximum number 3"
  otherwise). Measured with that cap saturated: ~50 s per customisation, so
  ~108 timestamps (image plus cloud mask) per hour in total. The backfill
  workflow runs in 330 minute slices and resumes from state in the private
  bucket; the concurrencies of all running jobs must sum to at most 3.
- **Eruption calendar**: `data/eruptions.csv`, 18 rows, from the GVP web
  service and Wikipedia wikitext via `scripts/scrape_eruptions.py`.

## 15. Milestone M3 status (2026-11-06)

Code complete and exercised end to end on the first 29 cutouts of the MSG3
training sample (all from March and April 2023, since the first backfill
slice ran in date order; later slices run in a fixed shuffled order).

- `thermal/features.py` builds the 26-feature matrix (10 radiances, 7
  brightness temperatures, solar zenith and relative azimuth, viewing
  zenith, lat, lon, day-of-year) identically for training and inference.
- `training/` fits a degree-2 polynomial ridge and a 3x128 GELU MLP, both
  predicting mean and log-variance, evaluates on held-out whole days, and
  exports numpy `.npz` artefacts that `thermal/model.py` runs with no torch.
- `thermal predict` applies the bucket's latest model to a timestamp and
  writes residual, z-score, observed and predicted quicklooks plus
  monitoring-region statistics.
- First numbers (29 images, 20% of days held out; a smoke test, not a
  result): MLP test RMSE 3.7 K, ridge 4.3 K, in IR3.9 brightness
  temperature; night-time training residual 1.6 K RMSE. The z-score spread
  on held-out days was 1.4, so the variance head is over-confident at this
  data volume.
- Detection check on 2024-03-16T22:00Z (Meteosat-10, fully cloudy): the
  residual image is flat apart from the eruption, maximum z-score 13.9,
  8 pixels above z=4 in the Reykjanes region. Cloud structure that
  dominated the raw IR3.9 image is removed by the model.
- **Full Meteosat-10 model (2026-11-08)**: 985 cutouts (15 of the 1000 were
  Meteosat-11 cover periods and were skipped), 3.94 M pixels, 465 training
  days, 116 held-out days. Held-out results in IR3.9 brightness temperature:

  | Model | All | Day (sza < 80) | Twilight | Night (sza > 100) | z-score std |
  |---|---|---|---|---|---|
  | MLP 3x128 | RMSE 2.06 K, MAD 0.93 K | 2.78 / 1.52 | 1.82 / 0.85 | 1.51 / 0.73 | 1.12 (93% within 2) |
  | Ridge deg 2 | RMSE 3.42 K, MAD 1.57 K | 3.83 / 2.15 | 3.33 / 1.51 | 3.13 / 1.26 | 1.98 |

  The MLP is promoted (`models/msg-0deg/MSG3/latest.json`). Residuals are
  worst in June (3.2 K) and best in December (1.0 K). Detection check on
  2024-03-16T22:00Z: maximum z-score 49, 21 pixels above z = 4, summed
  positive residual 2.24 (was 1.24 with the smoke model); the residual image
  is flat noise apart from the eruption.
- **Full Meteosat-11 model (2026-11-08)**: 980 cutouts from the 999 fetched
  for `msg-0deg_msg4_train.csv` (19 products in the 0° collection between
  May 2018 and January 2022 carry a Meteosat-9 `MSG2` identifier and were
  skipped; the platform-history table does not list them, so they are
  presumably short backup periods and need checking), 3.92 M pixels, 590
  training days, 147 held-out days. Held-out results in IR3.9 brightness
  temperature:

  | Model | All | Day (sza < 80) | Twilight | Night (sza > 100) | z-score std |
  |---|---|---|---|---|---|
  | MLP 3x128 | RMSE 2.28 K, MAD 1.02 K | 2.71 | 2.19 | 1.77 | 1.16 (92% within 2) |
  | Ridge deg 2 | RMSE 4.16 K, MAD 1.73 K | 3.76 | 4.05 | 4.70 | 1.97 |

  The MLP is promoted (`models/msg-0deg/MSG4/latest.json`, model id
  `mlp_20261108T125514`, early-stopped after 15 epochs). It is slightly
  worse than the Meteosat-10 model at night (1.77 K against 1.51 K) with a
  similar daytime error; months March to July are worst (2.5 to 2.8 K),
  November best (1.3 K). The workflow's detection check on
  2021-03-20T22:00Z did not run: `thermal predict` looked for the fresh
  cutout under the wrong local name (the same path bug fixed earlier in the
  live loop), now corrected; the timestamp is in the eruption list and is
  checked through the eruption-window processing instead. Result: the
  Fagradalsfjall onset (fissure opened about 20:45 UTC on 2021-03-20) was
  under full cloud in every sample of the first 24 hours; the 22:00 sample
  gives maximum z 2.0 and the 21 March 20:00 sample 3.8, so the first night
  of that small, cloud-covered eruption is not detected at z >= 4. The 15
  minute cadence and the full window will show when it first appears.
- Still open: compare the night-time noise floor with the instrument NEdT
  and add the spatial mean-residual map and histogram to the report; the
  ridge design matrix is fitted on 300 k rows for memory.

## 16. Milestone M4 status (2026-11-06)

- `thermal/products.py`: per timestamp, `residual.npz` (residual, z-score,
  predicted std, flags, lat, lon) in the private bucket and fixed-scale PNGs
  (ir39, ir39_pred, residual, zscore, ir108, vis06 by day only, clm) in the
  public bucket under `products/<sat>/<Y>/<M>/<D>/<stamp>/`. Flags: 1 invalid,
  2 saturated IR3.9 (radiance at count 1023 from the `chNN_cal` attribute),
  4 cloud, 8 cloud mask unavailable.
- `thermal/timeseries.py`: one row per region and timestamp with `sum_pos`,
  `max`, `max_z`, `n_above` (z > 4), `mean`, `vrp_w` (MIR method with the
  per-wavenumber to per-micron conversion, **[verify]** the constant and
  units), `n_sat`, `n_cloud`, `n_cloud_unknown`, `sza_mean`, platform and
  model id; monthly `.jsonl` shards in the public bucket updated by
  read-modify-write; `index.json` listing sources, regions and months.
- `thermal/live.py`: `process_timestamp` (fetch or reuse, model, products,
  rows) and `run_live` (candidates since the stored state, bounded by a
  lookback and a maximum count; nominal times are parsed from product ids so
  no per-product requests are made; state and index updated after each).
- Workflows: `live` (hourly cron, concurrency group, manual dispatch) and
  `process one timestamp`.
- Models are loaded per platform from `models/<sat>/<platform>/latest.json`;
  a timestamp whose platform has no model is recorded as an error and left
  for a later run.
- **Near-real-time embargo (found in M4)**: the Data Store returns 403 for
  image products younger than about one hour for this account (the cloud
  mask has no such limit). `thermal probe` measures it; the live loop only
  considers nominal times older than `live.min_age_minutes` (75) in
  `config/pipeline.yaml`, and a 403 is not retried.
- **Verified end to end** on 2026-11-06: three evening timestamps fetched,
  modelled, published to `products/` and `timeseries/msg-0deg/reykjanes/2026-11.jsonl`,
  state and `index.json` updated. The rows carry nonsense values (mean
  residual −0.69, z-scores in the thousands) because the 29-image smoke
  model extrapolates badly to a November night; they will be replaced once
  the full model exists. Rows are keyed by time, so reprocessing overwrites.
- **Scheduled runs need the default branch**: GitHub only fires cron
  schedules from the repository's default branch, so the hourly `live`
  workflow starts once this branch is merged (or made the default). Until
  then it can be dispatched manually.
- **Still to do**: a `reprocess` mode that re-runs existing products with a
  newer model (needed after every retrain and for the eruption backfill),
  and the parquet compaction of the shards for analysis.

## 17. Milestone M5 status (2026-11-06)

- `web/`: `index.html`, `app.js`, `style.css`, `config.js` and a vendored
  uPlot 1.6.30 (MIT) so the page has no third-party runtime dependency. No
  build step.
- Reads `index.json`, the monthly shards of the chosen source and region, and
  `data/eruptions.csv` (copied into the site at deploy). Filters in one row:
  range presets, source, region, statistic. One axis per chart: the chosen
  statistic above, cloud fraction below, cursors synced. Night shading from
  the mean solar zenith, eruption bands from the calendar, saturated samples
  marked, crosshair tooltip with every value, a table view, lines and bands
  broken at data gaps longer than 3 hours, URL hash state, selected light
  and dark themes with a toggle, phone layout without horizontal scroll.
- Clicking a point (or a table row, or arrow keys) shows the product PNGs
  for that time with previous/next navigation; the visible image is omitted
  at night.
- `pages` workflow publishes `web/` to GitHub Pages, writing `config.js`
  from the `B2_PUBLIC_URL` variable. It needs Pages enabled with source
  "GitHub Actions" in the repository settings and runs on pushes to the
  default branch or on dispatch.
- Verified locally in headless Chromium against the live bucket at desktop
  and phone widths in both themes: no console errors, no overflow.

## 18. Milestone M6 status (2026-11-06, in progress)

- `thermal backfill --mode process [--force]`: the resumable batch runner
  now also models and publishes (products, rows, index). With `--force` it
  re-makes existing products, which is the reprocess path after a retrain.
- `thermal eruption-windows`: timestamps covering every calendar eruption
  since 2021 with a 2 day margin, 3-hourly, plus hourly for the first 3 days
  of each eruption: 3976 timestamps in
  `data/samples/msg-0deg_eruptions.csv`. Fetching them is the `eruptions`
  backfill job (fetch mode); processing follows once the full models exist.
- `thermal validate`: reads the public shards over HTTP, reports per
  eruption the first sample above a threshold and its delay from the
  calendar start, false alarms outside the buffered windows, and exports one
  CSV per eruption window for the effusion-rate analysis.
- **Preview (2026-11-08)**: the 162 eruption-window cutouts fetched before
  the pause were processed with the full Meteosat-10 MLP (`--only-stored`,
  about 140 of them in the Meteosat-10 era). `thermal validate` with
  max_z >= 4, delays counted from 00:00 UTC on the calendar start date:

  | Eruption | Samples | Hits | First hit | Peak z |
  |---|---|---|---|---|
  | Litli-Hrútur 2023-07-10 | 22 | 6 | 2023-07-11 09:00 | 98 |
  | Sundhnúkur 1, 2023-12-18 | 9 | 2 | 2023-12-19 03:00 | 239 |
  | Sundhnúkur 2, 2024-01-14 | 8 | 0 | none | 3.8 |
  | Sundhnúkur 3, 2024-02-08 | 5 | 3 | 2024-02-08 09:00 | 518 |
  | Sundhnúkur 4, 2024-03-16 | 30 | 11 | 2024-03-16 22:00 | 68 |
  | Sundhnúkur 5, 2024-05-29 | 16 | 5 | 2024-05-29 14:00 | 55 |
  | Sundhnúkur 6, 2024-08-22 | 12 | 4 | 2024-08-23 21:00 | 26 |
  | Sundhnúkur 7, 2024-11-20 | 14 | 4 | 2024-11-21 01:00 | 1010 |
  | Sundhnúkur 8, 2025-04-01 | 1 | 0 | none (only sample is pre-onset) | 1.3 |
  | Sundhnúkur 9, 2025-07-16 | 25 | 5 | 2025-07-16 15:00 | 24 |

  No false alarms in 70 quiet samples. Sundhnúkur 2 (two days, January,
  8 sparse samples) peaked at z 3.8, just under the threshold; the dense
  hourly onset sampling of the full fetch is what that case needs.
- The hourly `live` schedule has in fact been running since 2026-11-06
  because this branch is the repository's default branch; its early rows
  used the smoke model and are being reprocessed with the full model.
- **Processing pass 1 (2026-11-08 12:49 UTC)**: the first `eruptions-process`
  run (`--only-stored`) found 413 stored cutouts, processed 211 and failed
  202. The failures left no trace in the log because the runner only wrote
  the error into the state file; it now logs every failure and the summary
  carries a count by error message. The failed timestamps are all in the
  Meteosat-11 era, whose model was still training when the run started
  (hypothesis, to be confirmed by the retry). The fetch job stood at 440
  done, 4 failed, 3,536 remaining at 13:47 UTC after its first slice
  since the restart (188 timestamps in 5 hours at concurrency 2).
- **Processing pass 2 (2026-11-08 18:55 UTC)**: with the Meteosat-11 model in
  place the 202 failed timestamps and the newly stored ones processed
  cleanly (416 processed, 0 failed, 627 done). The fetch job reached 821
  done, 4 failed, 3,155 remaining at 23:55 UTC (204 per 5 hour slice).
- **Progress to 2026-11-10 01:17 UTC**: fetch at 1,682 done, 2 failed, 2,294
  remaining; 1,491 timestamps modelled and published (every processing pass
  since the Meteosat-11 model clean). Slice throughput varied from 112 to
  233 timestamps per 5 hours with Data Tailor load (European daytime is
  slowest).
- **Stalled on Actions minutes**: from 01:08 UTC on 2026-11-10 every
  dispatched job failed within two seconds with no runner assigned and no
  log, the signature of an exhausted Actions quota on a private repository.
  The fetch chain broke at that point (a failed slice does not re-dispatch).
  Both jobs are resumable from their state files: re-dispatch `backfill.yml`
  with job `eruptions` (fetch, chain true) and `eruptions-process` (process,
  only_stored) once minutes are available again.
- **Fetch and processing complete (2026-11-15 13:38 UTC)**: all 3,976
  eruption-window timestamps fetched and processed, none failed. One fetch
  slice was lost to a GitHub runner failure on 2026-11-15 and restarted by
  the check-in; the state files made the restart lossless.
- **Full validation (2026-11-15)**: `thermal validate` on 4,050 public rows.
  Onsets are the first sample at or above the threshold on or after the
  calendar start date (hourly sampling for the first three days, 3-hourly
  after). "Clear" and "cloudy" count samples during the eruption with under
  and over half of the Reykjanes region flagged cloudy by the cloud mask.

  | Eruption | Samples | First hit, z >= 4 | First hit, z >= 8 | Peak z | Detected clear, z >= 8 | Detected cloudy, z >= 8 |
  |---|---|---|---|---|---|---|
  | Geldingadalir 2021-03-19 | 1552 | 03-19 21:00 | 03-22 06:00 | 489 | 201/295 | 178/1225 |
  | Meradalir 2022-08-03 | 232 | 08-03 15:00 | 08-03 15:00 | 158 | 36/57 | 18/143 |
  | Litli-Hrútur 2023-07-10 | 296 | 07-10 18:00 | 07-10 19:00 | 141 | 67/96 | 21/168 |
  | Sundhnúkur 1, 2023-12-18 | 112 | 12-18 23:00 | 12-18 23:00 | 519 | 0/4 | 14/76 |
  | Sundhnúkur 2, 2024-01-14 | 104 | 01-14 09:00 | 01-14 09:00 | 180 | 6/25 | 7/47 |
  | Sundhnúkur 3, 2024-02-08 | 96 | 02-08 07:00 | 02-08 07:00 | 1636 | 28/35 | 3/13 |
  | Sundhnúkur 4, 2024-03-16 | 520 | 03-16 21:00 | 03-16 21:00 | 170 | 89/154 | 46/334 |
  | Sundhnúkur 5, 2024-05-29 | 280 | 05-29 05:00 (false, sunrise) | 05-29 13:00 | 280 | 37/41 | 41/207 |
  | Sundhnúkur 6, 2024-08-22 | 208 | 08-22 22:00 | 08-22 22:00 | 386 | 17/21 | 34/155 |
  | Sundhnúkur 7, 2024-11-20 | 240 | 11-21 00:00 | 11-21 00:00 | 1015 | 88/118 | 21/90 |
  | Sundhnúkur 8, 2025-04-01 | 88 | 04-01 07:00 (false, sunrise) | none | 5 | 0/7 | 0/17 |
  | Sundhnúkur 9, 2025-07-16 | 248 | 07-16 06:00 | 07-16 06:00 | 88 | 6/22 | 31/194 |

  False alarms in the 218 samples outside the buffered windows (all of them
  in the two-day margins before eruptions): 7 at z >= 4 (peaks 4.0 to 7.3,
  at most 19 pixels above threshold, several at twilight) and none at
  z >= 8. Where the calendar records the onset time, the first z >= 8 sample
  is the first hourly sample after it: Sundhnúkur 3 (06:07, hit 07:00), 4
  (20:23, hit 21:00), 5 (12:45, hit 13:00), 6 (21:25, hit 22:00); Sundhnúkur
  9 (03:54) was first seen at 06:00 after two fully cloudy samples.

  Findings: (1) z >= 8 is the better operational threshold for `max_z` on
  this model: it removes every false alarm and every pre-onset hit while
  keeping 11 of 12 detections and the same onset hour for 9 of them. The
  z >= 4 false alarms cluster at twilight, where the model is weakest.
  (2) Cloud is the main limitation: during eruptions most clear samples are
  detected (for example 37/41 in Sundhnúkur 5, 88/118 in Sundhnúkur 7),
  while most cloudy ones are not. (3) Sundhnúkur 8, a small eruption of a
  few hours under complete cloud, is not detected. (4) The Geldingadalir
  onset under cloud only reaches z 4 to 8 for its first days. (5) The 218
  quiet samples all sit in pre-eruption margins, so the false-alarm rate is
  a rough estimate; a held-out sample of quiet days across all seasons is
  needed for a proper one.

## 19. Milestone M7: SEVIRI rapid scan service (started 2026-11-15)

The rapid scan service (RSS, `msg-rss`) images the northern third of the disk
every 5 minutes from 9.5°E. It is flown by the same MSG satellites that rotate
through the 0° slot, but the 0° models are not reused, because the viewing
geometry differs: Iceland is about 28.5° of longitude from the sub-satellite
point instead of 19°, so the view zenith angle over Reykjanes is a few degrees
higher, the atmospheric path is longer and the satellite azimuth (hence the
scattering and glint geometry by day) changes. In 0° training data each pixel
has a fixed view zenith angle, so the network has effectively learnt it as a
function of latitude and longitude, and would be extrapolating on RSS.

- **Platform history** (`platforms.yml` on the RSS collection, weekly steps,
  recorded in `data/platform_history.csv` with source `msg-rss`, dates to a
  week): Meteosat-8 (`MSG1`) 2008-05 to 2013-03, Meteosat-9 (`MSG2`) 2013-03
  to 2018-03, Meteosat-10 (`MSG3`) 2018-03 to 2023-03, Meteosat-11 (`MSG4`)
  since 2023-03-30, with short backup swaps. Most years have a three to four
  week winter gap with no RSS products; the 2024 gap (1 to 29 February)
  covers Sundhnúkur 3 (8 to 9 February 2024), so that eruption has no RSS
  imagery. Every Sundhnúkur eruption was imaged on RSS by Meteosat-11, so the
  eruption windows need only the `MSG4` RSS model; `MSG3` covers Fagradalsfjall
  2021 and 2022, and `MSG1`/`MSG2` the older eruptions.
- **Training**: one model per RSS platform, 1,000 stratified non-eruption
  images each (`data/samples/msg-rss_<platform>_train.csv`, drawn only from
  weeks when that platform was alone on the RSS slot, balanced over month and
  hour), trained with `train.yml` exactly as for 0°.
- **Native route verified 2026-11-15**: `l15_method: native` (download the
  product zip, about 37 MB, extract the `.nat`, crop with satpy, mask outside
  the box) gives a 50 x 201 cutout on the same grid as the RSS cloud mask.
  On 2024-11-21T01:00Z (Sundhnúkur 7, mostly clear) the hottest IR3.9 pixel is
  saturated at exactly the channel's saturation radiance at 63.93°N 22.56°W,
  within about a pixel of the fissure and lava field. Timing per timestamp:
  5.4 s download, 0.4 s extraction, 2.9 s crop; the cloud mask through the
  Data Tailor (25 to 45 s, three at a time) is now the bottleneck.
- **Eruption windows**: Sundhnúkur 1 to 9 at full 5-minute resolution with
  a 2-day margin, 52,704 timestamps, split into
  `msg-rss_eruptions_onsets.csv` (one day before to two days after each start
  date, 7,776 timestamps, fetched first) and `msg-rss_eruptions_rest.csv`
  (44,928). Fagradalsfjall 1 to 3 are left for later.
- **Throughput**: the Data Tailor allows three customisations at a time per
  account and each timestamp needs two (image and cloud mask), which caps
  fetching at roughly 1,500 timestamps a day; the full RSS set needs about
  five weeks. Raw storage is about 0.5 MB per timestamp (26 GB in all).
- **Blocker found 2026-11-15**: the Data Tailor `HRSEVIRI` chain
  mis-georeferences RSS level 1.5 images. Test fetch at 2024-03-16T22:00Z
  (Meteosat-11 on RSS, product `MSG4-SEVI-MSG15-0100-NA-20240316215918...`,
  `origin 2321 1`): the output grid has a pixel spacing of about 5,520 m,
  against about 2,990 m in the cloud mask cut from the same timestamp, and
  every valid pixel in every channel equals that channel's calibration offset
  (zero counts). The tailor crops our box in its own wrong geometry, which
  lands on the unscanned part of the array. The RSS cloud mask (`MSGCLMK` on
  `EO:EUM:DAT:MSG:RSS-CLM`, 50 x 203 pixels) is correct. RSS image fetching
  through the Data Tailor is therefore unusable; the alternative is to
  download the native files (about 36 MB each) and crop them ourselves. The
  bad test cutout is `raw/msg-rss/2024/03/16/20240316T220000_l15.nc` in the
  private bucket and must be overwritten or deleted before any RSS backfill,
  since the backfill reuses stored cutouts.

### RSS plan and resume checklist (written 2026-11-15, nothing RSS fetched yet)

State when paused: the native route works and is merged; the per-satellite
training lists and the Sundhnúkur eruption lists are committed; no RSS
backfill has been started. The only RSS data in the private bucket are the
test cutouts for 2024-03-16T22:00Z and 2024-11-21T01:00Z (both from the
native route, correct).

Decision still open: fetch the RSS cloud masks through the Data Tailor (as
now; it works but caps throughput at about 5,800 timestamps a day, so the full
job is about 10 days) or switch them to direct download too (product about
130 KB, read with satpy's `seviri_l2_grib` reader, crop and mask as for the
images; removes the Data Tailor entirely, estimated 3 to 6 days, limited by
EUMETSAT download rates). The recommendation is to switch, test it with
`fetch-one.yml` on the same two nights, and check that the cloud mask still
lands on the image grid.

Steps, in order:

1. Done 2026-11-17: direct cloud mask route (`clm_method: native`, GRIB read
   with satpy's `seviri_l2_grib` reader and eccodes, put on the image
   cutout's grid by projection coordinates). Switching was required, not
   optional: the Data Tailor's RSS masks are 50 x 203 pixels against 50 x 201
   for the native images, and the products step overlays mask and image
   pixel for pixel. The products step now also aligns any mask of a different
   shape by coordinates (or treats it as unavailable) instead of failing.
   Also done 2026-11-17: process-mode backfills write time series rows through
   `timeseries.ShardBuffer`, which reads each monthly shard once per run and
   writes changed shards every 100 timestamps or 5 minutes and at the end,
   instead of a full read and rewrite of the month for every timestamp (which
   grows quadratically with a month's length, about 9,000 rows a month at 5
   minute cadence). A timestamp is marked done only after its rows are
   written, and one whose products exist but whose rows are missing is
   re-made, so an interrupted run loses nothing.
   Also done 2026-11-17: `train.yml` installs satpy for `msg-rss` (its
   detection check fetches an image natively), and `thermal fetch
   --quicklook` renders only VIS006, IR_039 and IR_108 (plus the cloud mask)
   instead of all 11 channels.
   Step 5 check (2026-11-17, both test nights): the native cloud mask lands on
   exactly the image grid (50 x 201, identical projection and geolocation
   after adopting the image's projection) and agrees with the Data Tailor's
   mask (21 November 01:00: 70% cloud, 21% clear land, 10% clear sea against
   69%, 24% and 7%). **Finding: the MSG cloud mask product stops at a view
   zenith angle of about 75.9 deg** (its footprint edge is at 75.9 deg at both
   its south-western and north-eastern extremes), and from 9.5 deg E the whole
   Reykjanes region is at 75.9 to 76.8 deg (Sundhnúkur 76.5 deg). So RSS rows
   for Reykjanes have no cloud information (`n_cloud_unknown` = `n_valid`);
   from 0 deg the region is at about 74.3 deg and is covered. The RSS image
   itself is valid there. Options for RSS cloud information over Reykjanes:
   the nearest 0 deg cloud mask (15 minute cadence, a different view so cloud
   tops are displaced by parallax, but usable as a region-level indicator), or
   a simple cloud test from the RSS channels themselves. The RSS cloud mask is
   still fetched: it costs about 3 s and covers the rest of the box (for
   example Holuhraun).
   Step 6 check (2026-11-17): `thermal process --sat msg-rss --model-sat msg-0deg
   --dry-run` (workflow process-one, inputs model_sat and dry_run) pushed two
   timestamps through the whole chain with the 0 deg MSG4 model, keeping every
   write on the runner. Reykjanes rows against the 0 deg (MSG3) rows for the same
   times, during Sundhnúkur 7:

   | time (2024-11-21) | source | n_valid | max | max_z | n_sat | VRP (GW) |
   |---|---|---|---|---|---|---|
   | 01:00 | RSS | 107 | 3.448 | 1587 | 2 | 21.9 |
   | 01:00 | 0 deg | 126 | 3.450 | 1010 | 6 | 23.7 |
   | 13:00 | RSS | 108 | 2.714 | 125 | 1 | 10.5 |
   | 13:00 | 0 deg | 126 | 2.646 | 187 | 2 | 8.5 |

   (RSS cloud is unknown, as expected.) The run found two faults, both fixed
   before any RSS backfill: cutouts made by the native route were never
   uploaded (the store step sat in the Data Tailor branch only), and a Data
   Tailor-era RSS cloud mask (50 x 203) was still in the bucket and was reused.
   A stored cutout for a native source is now reused only if it was cropped
   locally (its `source` attribute); an older one is fetched again and
   overwritten. `already_stored` is therefore never true for native sources,
   so the fetch itself checks what is stored.
   Step 7 lists: timestamps in the two known MSG4 RSS outages (2024-02-01 to
   2024-02-29, i.e. all of Sundhnúkur 3, and 2025-01-30 to 2025-02-27) were
   removed from the RSS lists (onsets 7,776 to 6,912, rest 44,928 to 44,064,
   MSG4 training 1,000 to 984): they all fail with "no product found".
   Sundhnúkur 3 is covered by the 0 deg series only.
2. Fetch the Meteosat-11 RSS training set: `backfill.yml` with sat
   `msg-rss`, job_id `rss-msg4-train`, list
   `data/samples/msg-rss_msg4_train.csv`, mode fetch, chain true. The
   workflow installs satpy itself when sat is `msg-rss`.
3. Fetch the eruption onsets: job_id `rss-eruptions-onsets`, list
   `data/samples/msg-rss_eruptions_onsets.csv` (7,776 timestamps). Expect
   "no product found" failures for Sundhnúkur 3: there are no RSS images
   from 2024-02-01 to 2024-02-29.
4. Train the Meteosat-11 RSS model: `train.yml` with sat `msg-rss`,
   platform `MSG4`, list `data/samples/msg-rss_msg4_train.csv`, check_time
   `2024-11-21T01:00:00Z` (clear night, saturated hotspot). The model lands
   at `models/msg-rss/MSG4/latest.json`, separate from the 0° models.
   **Done 2026-11-17**: 912 cutouts (914 fetched of 984; 73 timestamps had no
   RSS product after three tries, scattered single gaps 2023 to 2026),
   3.64 M pixels, 409 training and 102 held-out days (no February in the
   training split: two of the three MSG4 Februaries are RSS outages).
   Held-out IR3.9 brightness temperature against the 0° Meteosat-11 model:

   | Model | All RMSE / MAD | Day | Twilight | Night | z std (within 2) |
   |---|---|---|---|---|---|
   | RSS MLP 3x128 | 2.49 / 1.08 K | 3.27 | 2.14 | 1.85 | 1.16 (92%) |
   | RSS ridge deg 2 | 4.47 / 1.94 K | 4.28 | 4.55 | 4.56 | 2.04 |
   | 0° MLP (MSG4) | 2.28 / 1.02 K | 2.71 | 2.19 | 1.77 | 1.16 (92%) |

   The MLP is promoted (`mlp_20261117T225716`, early-stopped after 15
   epochs). Twilight and night match the 0° model; daytime is about 0.5 K
   worse, plausibly the more oblique view (76.5 deg against 74.3 deg) with
   more solar reflection in the 3.9 um band. May to July are worst (3.0 to
   3.4 K), November best (1.3 K), as for 0°. The detection check did not
   run: the Data Store answered 504 Gateway Time-out for the 01:00 product
   for 25 minutes (alongside "maximum number of connections exceeded"
   while the onsets backfill ran at concurrency 6), and the run was
   cancelled. Re-run it later with `process-one` (dry run).
   Re-run 2026-11-23 (process-one, dry run, the RSS model): 2024-11-21T01:00
   max_z 589, max 3.448 (saturated, n_sat 2), VRP 21.9 GW, 29 pixels above
   threshold; fetch and crop took 32 s.
   **Data Store load.** On 2026-11-17 from about 21:00 UTC the Data Store
   answered most downloads with 504 Gateway Time-out and "maximum number of
   connections exceeded" while the onsets fetch ran at concurrency 6; only 2
   timestamps completed in two hours and the chain was cancelled at 1,088
   done, 127 failed. It was restarted on 2026-11-23 at concurrency 1 (about
   2 to 3 timestamps a minute), which is the rate to use for RSS fetches.
   Onsets fetch finished 2026-11-26: 6,346 of 6,912 stored; the 566 missing
   are almost all Sundhnúkur 9 (15 to 17 July 2025: no RSS products, checked
   again on 2026-11-27 for the 9 that had failed on a transient search error).
5. Process the onsets (`mode process`, `only_stored true`, job_id
   `rss-eruptions-onsets-process`) and compare the RSS time series with the
   0° one at matching times: onset times, peak z, saturation counts.
   Run at **concurrency 1**: at concurrency 4 the process crashed with a
   segmentation fault within minutes, with no satpy work involved; the likely
   cause is concurrent netCDF/HDF5 reads with two HDF5 builds loaded (the RSS
   workflow installs satpy). About 10 timestamps a minute on one worker.
   Started 2026-11-27 (job `rss-eruptions-onsets-process`).
6. Fetch and process the rest of the windows (`msg-rss_eruptions_rest.csv`,
   44,928 timestamps), then the other three satellites' training sets
   (`msg-rss_msg1/2/3_train.csv`) when the older eruptions are wanted.
7. Website: `msg-rss` appears in the source selector automatically once its
   shards exist (the app lists every source in `index.json`). At 5 minute
   cadence a window has 12 times more rows than 0°; check the chart and the
   monthly shard sizes stay manageable.

Known gotchas: process-mode runs for any source share the `live`
concurrency group, so RSS and 0° processing never run at once; a fetch with
an existing cutout reuses it unless `force` is set; the 1-hour near-real-time
embargo applies to RSS images too.

## 20. Licensed third-party software: RTTOV

RTTOV (EUMETSAT NWP SAF) is used for radiative transfer modelling of the SO2
plume work (section 11). Licence: personal NWP SAF licence for Talfan Barnie
(agreed 2026-11). Relevant terms: use only by the licensee, within their own
organisation and under their direct operational control (art. 3.1); no
redistribution, transfer or sub-licensing of the software or any part of it
to third parties (art. 3.5); keep EUMETSAT's copyright notices and mention
EUMETSAT's property rights when publishing results (art. 5.1); on
termination, certify that all copies have been destroyed (art. 9.5).

How it is handled:

- **Never in the repository.** `.gitignore` excludes RTTOV archives,
  coefficient files (`rtcoef_*`, `sccldcoef_*`, `scaercoef_*`, ...) and
  `licensed/`; `tests/test_licensed_files.py` fails CI if such a file, a
  Fortran source, an `.H5` file, RTTOV header text or any tracked file over
  5 MB is ever committed.
- **Stored only in the private bucket** under `licensed/rttov/`.
- **Run only on throwaway runners** in workflows that are started by hand
  (`workflow_dispatch`), never on pull requests, and only in this repository
  (`if: github.repository == 'TalfanBarnie/thermal'`). They download from the
  private bucket, build and run in `$RUNNER_TEMP`, and save only our outputs.
  No RTTOV file or build goes to GitHub artifacts or the Actions cache
  (caches can be read by pull-request workflows, including from forks); a
  compiled build, if kept, goes to the private bucket. Steps never print file
  contents.
- **Not read in Claude sessions.** The RTTOV source and coefficients do not
  enter the assistant's environment; code is written against the public
  user guide and Python interface documentation.
- **Write access to the repository stays with the licensee**: anyone who can
  edit workflows could reach the private bucket secret, and with it RTTOV.
- **Outputs.** Retrievals, emission rates and figures are published with the
  credit line below. Large lookup tables of RTTOV-simulated radiances stay in
  the private bucket.
- **Copy inventory** (for art. 9.5): the licensee's own download; the private
  bucket prefix `licensed/rttov/` (archive, coefficients, any compiled build).
  Runners keep nothing. As of 2026-11-29 the bucket holds
  `licensed/rttov/rttov141.tar.xz` (RTTOV 14.1, uploaded by the licensee) and,
  from `rttov-coefs.yml`, `licensed/rttov/coefs/rttov141_seviri_coefs.tar.xz`
  (8.2 MB; sha256 c1e42ccb...b0709) with `rttov141_seviri_sha256.txt` and
  `rttov141_seviri_all_downloaded.tsv` (names and sizes of all 1,087 files,
  11.5 GB, that the download script fetched; only the 28 SEVIRI/MSG files,
  47.9 MB, were kept).
- **SEVIRI coefficients kept** (MSG1 to MSG4 each, under `rtcoef_rttov14/`):
  `rttov13pred54L/rtcoef_msg_N_seviri_7gas.dat` (optical depth, variable SO2
  among the seven gases), `aertable_visir/rttov_aertable_msg_N_seviri_{opac,
  cams_43r3,icon}.dat` (aerosol), `hydrotable_visir/rttov_hydrotable_msg_N_seviri.dat`
  (cloud) and `mfasis_nn/...` (visible fast cloud model, not needed at night).
  A future download should not need the whole 11.5 GB: the script fetches
  everything when every question is answered yes.

First build and test (2026-11-29, workflow `rttov-test.yml`, about 5 minutes):
RTTOV 14.1 compiles with gfortran-openmp via `Makefile.PL RTTOV_F2PY=1; make`
(the interactive `rttov_compile.sh` does not take scripted answers), with
Python 3.11, numpy < 2 and setuptools < 74 (numpy 1.x f2py needs distutils).
Clear-sky SEVIRI (Meteosat-11, `rtcoef_msg_4_seviri_7gas.dat`) over the sea
off Reykjanes, a smooth subarctic-winter column (surface air 276 K, sea 279 K),
night, view zenith 76.5 deg (RSS) and 74.3 deg (0 deg), SO2 in a layer:

| case | BT10.8 - BT8.7 | dBT 8.7 | dBT 7.3 | dBT 3.9 | dBT 10.8, 12.0 |
|---|---|---|---|---|---|
| RSS, no SO2 | 2.48 | | | | |
| RSS, 5 DU at 850-800 hPa (1.5-1.8 km) | 2.51 | -0.03 | -0.07 | -0.00 | 0 |
| RSS, 10 DU at 850-800 hPa | 2.54 | -0.06 | -0.13 | -0.01 | 0 |
| RSS, 20 and 50 DU at 850-800 hPa | 2.58 | -0.09 | -0.17 | -0.01 | 0 |
| 0 deg, 10 DU at 850-800 hPa | 2.48 (vs 2.39) | -0.09 | -0.14 | -0.01 | 0 |
| RSS, 10 DU at 700-600 hPa (3-4 km) | 2.96 | -0.47 | -0.85 | -0.08 | 0 |

Findings: (1) SO2 changes only 8.7, 7.3 and, negligibly, 3.9 um; 10.8 and
12.0 are untouched, as expected. (2) A low plume gives almost no signal: at
these view angles the clear-sky 8.7 um brightness temperature (268 K) is close
to the plume's own temperature (267 K), so there is no thermal contrast; the
same 10 DU at 3-4 km (about 255 K) gives eight times more. (3) The flat
response above 20 DU is `ApplyRegLimits` clipping SO2 to the coefficient
training envelope (stretched by 20%); high, low-level volcanic SO2 is outside
that envelope, where the guide says SO2 errors are largest. (4) The observed
plume raised BT10.8 - BT8.7 by 2 to 8 K, which a low SO2 layer within the
training range cannot produce in this column; candidates: a much larger or
higher/colder plume, aerosol or droplet absorption at 8.7 um (sulphate), or a
real atmosphere with more contrast (e.g. a surface inversion). Modelled
clear-sky BT10.8 - BT8.7 is 2.5 K against about 4 K observed, so a realistic
profile matters. RTTOV's sea emissivities at 76.5 deg are 0.84 (8.7 um) and
0.86 (10.8 um).

Experiments on the real column (2026-11-29, `rttov-test.yml` run 4): Keflavik
radiosonde 2024-11-21 00 UTC (Wyoming archive; cold northerly outbreak, 269 K at
the surface, moist layer to 1.4 km capped by an inversion near 1.6-1.8 km, wind
from 352-9 deg at 11-17 m/s up to 3 km), sea skin 279 K, RSS view (76.5 deg),
night. Change against the clear case (K), regression-limit clipping off; with
clipping on, SO2 at 0.9-1.4 km saturates at 50 DU (dBT8.7 -0.53):

| case (layer) | 10.8-8.7 | 12-10.8 | 3.9 | 7.3 | 8.7 | 10.8 | 12.0 | 13.4 |
|---|---|---|---|---|---|---|---|---|
| clear | 3.07 | -2.56 | | | | | | |
| SO2 50 DU, 1.0-1.4 km | 4.70 | -2.56 | -0.10 | -0.99 | -1.63 | 0 | 0 | 0 |
| SO2 200 DU, 1.0-1.4 km | 7.27 | -2.56 | -0.29 | -1.24 | -4.20 | 0 | 0 | 0 |
| SO2 200 DU, 1.7-2.0 km | 8.18 | -2.56 | -0.25 | -2.09 | -5.11 | 0 | 0 | 0 |
| SO2 200 DU, 2.4-2.8 km | 11.86 | -2.56 | -0.61 | -3.75 | -8.79 | 0 | 0 | 0 |
| sulphate 1e-7 kg/kg, 1.0-1.4 km | 3.53 | -2.28 | -2.28 | -0.15 | -1.82 | -1.36 | -1.08 | -0.98 |
| sulphate 1e-6 kg/kg | 3.63 | -1.40 | -10.35 | -0.83 | -10.26 | -9.71 | -8.55 | -3.76 |
| liquid cloud 1e-6 kg/kg, Deff 10 um | 3.56 | -2.25 | -1.97 | -0.20 | -2.12 | -1.63 | -1.32 | -1.05 |
| liquid cloud 1e-5 kg/kg | 4.21 | -1.17 | -9.48 | -0.99 | -11.95 | -10.81 | -9.43 | -4.22 |

Observed plume signature (`thermal composites --reference 2024-11-20T03:05`):
plume pixels (BT10.8 - BT8.7 risen > 2 K) minus plume-free pixels nearby, same
image:

| time | n | 3.9 | 7.3 | 8.7 | 9.7 | 10.8 | 12.0 | 13.4 | 10.8-8.7 plume / bg | heading |
|---|---|---|---|---|---|---|---|---|---|---|
| 01:00 | 11 | +0.52 | -1.34 | -6.59 | -1.67 | -3.70 | -3.24 | -1.52 | 6.87 / 3.98 | 183 deg |
| 03:05 | 33 | -3.01 | -1.57 | -7.38 | -1.22 | -2.46 | -1.65 | -0.53 | 8.76 / 3.84 | 175 deg |

Interpretation: (1) the plume cools 10.8 and 12.0 um by 1.6-3.7 K, which SO2
cannot do (it leaves them unchanged), so the plume also carries particles:
sulphate droplets or water droplets, which have almost the same SEVIRI
fingerprint (8.7 : 10.8 : 12.0 about 1.3 : 1 : 0.8, 3.9 um cooled more than
10.8 um, BT12.0 - BT10.8 less negative), at roughly 1e-7 kg/kg sulphate or
1e-6 kg/kg water in a 350 m layer. SEVIRI cannot tell these two apart. (2) The
8.7 um deficit beyond that particle fingerprint (about -4 K at 03:05, -2 K at
01:00) is the SO2 part; with the 7.3 um deficit (-1.6 K) it points to a low
plume (1-2 km) of order 100-200 DU near the vent, well outside RTTOV's SO2
training range, so the number is an order of magnitude only. A high plume
would cool 7.3 um much more. (3) The model's clear-sky BT10.8 - BT8.7 (3.1 K)
is now close to the observed background (3.8-4.0 K); observed background BT10.8
is about 3 K warmer than modelled, so the sea skin is probably above 279 K or
the marine boundary layer differs from Keflavik's. (4) The plume heading (175-183
deg) matches the wind at several heights (0.6, 1.0-1.4, 1.6-2.2 and 2.4-3 km),
so it does not fix the height; parallax (about 4 km horizontal shift per km of
height away from the satellite at this view angle) biases it and could itself
be used, with the 0 deg view, for a stereo height. (5) This confirms the
predictor leak (section 11): along the plume BT8.7 drops 7 K while BT10.8 drops
2.5 K, so the background model, which predicts IR3.9 partly from 8.7 um, predicts
too little IR3.9 there.

Credit line for the README, figures and papers: "Radiative transfer
calculations use RTTOV, developed by the EUMETSAT NWP SAF; RTTOV is the
property of EUMETSAT", plus the citation recommended in the RTTOV
documentation for the version used.

## 21. Remaining items to verify

- Exact handover times in `data/platform_history.csv` (the backfill records
  the platform of every fetched product, which will confirm them).
- RSS and FCI collection ids and Data Tailor product types.
- Saturation handling and flagging in the level 1.5 cutout.
- Cloud mask value semantics, in particular how no-data is encoded.
- Radiance units and the conversion needed for the MIR method constant.
- Whether solar/satellite azimuth should be computed from first principles or
  read from product metadata.
