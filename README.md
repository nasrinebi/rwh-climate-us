# Rainwater harvesting storage under climate change in US cities

Code for the article "Irrigation demand under warming and rainwater harvesting
storage needs in US cities" (N. Alamdari, Nature Cities, under review).

The workflow simulates rainwater harvesting tanks at a daily time step from
1981 to 2100 in 395 US urban areas (Census 2020 urban areas with at least 50,000
residents), with building stocks from USA Structures and rainfall from 47 LOCA2
downscaled CMIP6 simulations (SSP2-4.5 and SSP3-7.0). For each building and
demand design it finds the storage that met 0.8 water-supply reliability in
1981-2010, follows the reliability of that storage through moving 30-year
windows, and estimates when the change emerges from internal variability.

The tank model is RASP v2, a Python rewrite of the Rainwater Analysis and
Simulation Program used in Alamdari et al. (2018), Resources, Conservation and
Recycling 132, 178-189.

## Contents

```
rasp/              tank model and analysis functions
  model.py           RASP v2: hourly or daily steps, three operating rules, batch runs
  emergence.py       design depth, lapse year and time of emergence
  legacy.py          line-by-line translation of the 2017 MATLAB Rain.m (tests only)
  figstyle.py        figure style
scripts/           numbered workflow steps (s00 to s32), described below
tests/             regression and end-to-end tests on synthetic data
docs/              notes on the MATLAB-to-Python port and its verification
data_static/       Natural Earth 1:50m state outlines (public domain)
config.example.yml folders, data sources and study settings
config_stage3.yml  simulation and analysis settings
environment.yml    conda environment (pinned minor versions)
conda-win64.lock   exact package list used for the article (Windows 64-bit)
```

## Installation

The workflow was run on Windows with Miniforge. It also runs on Linux and
macOS (use `environment.yml`; the lock file is for Windows only).

```
git clone https://github.com/<user>/rwh-climate-us.git
cd rwh-climate-us
mamba env create -f environment.yml
conda activate rwh
python -m pytest -q tests
```

For the exact environment used for the article (Windows):
`conda create -n rwh --file conda-win64.lock`

## Configuration

Copy `config.example.yml` to `config.yml` and set `root:` to the folder where
data and results should be written (default `C:/RWH_US`). If `config.yml` does
not exist, the template is used. A free Census API key
(https://api.census.gov/data/key_signup.html) is optional; put it in
`config.yml`, which is excluded from version control. The environment variable
`RWH_ROOT` overrides `root:`.

Folders created under the root:

```
data/raw/        downloaded data, one sub-folder per dataset
data/interim/    temporary files
data/processed/  study units and model inputs
results/         simulations and analysis tables
figures/         figures and the plotted numbers as CSV
logs/            one log file per step
archive/         data archive written by step 32
```

## Workflow

Run the steps in order from the repository folder, for example
`python scripts/s00_make_folders.py`. Each script describes its method, options
and outputs in its header, and writes a log to `logs/`.

### Data acquisition

| Step | Script | Purpose | Approximate size or time |
| --- | --- | --- | --- |
| 0 | `s00_make_folders.py` | create the folder tree | seconds |
| 1 | `s01_check_endpoints.py` | check data providers, record zarr chunking | < 50 MB |
| 1b | `s01b_measure_transfer.py` | measure transfer rates for the extraction plan | 1-2 GB |
| 2 | `s02_download_census.py` | Census 2020 urban areas and tracts, ACS 2018-2022 | about 0.2 GB |
| 3 | `s03_download_svi.py` | CDC/ATSDR SVI 2022 | < 50 MB |
| 4 | `s04_download_epa_cso.py` | EPA combined sewer overflow outfalls | < 1 MB |
| 5 | `s05_download_usa_structures.py --all --delete-zips` | USA Structures by state | about 42 GB streamed |
| 5b | `s05b_query_usa_structures.py` | alternative to step 5: query the feature service by urban area | |
| 6 | `s06_build_study_units.py` | urban areas, tract links and climate sampling points | minutes |
| 7 | `s07_extract_loca2.py` | LOCA2 daily pr, tasmax, tasmin at the sampling points (use `--dry-run` first) | hours to days |
| 7c | `s07c_cmip6_tas.py` | monthly tas of the CMIP6 runs downscaled by LOCA2 | minutes to hours |
| 8 | `s08_extract_conus404.py` | CONUS404 and CONUS404-PGW hourly precipitation | hours to days |
| 9 | `s09_extract_gridmet_aorc.py gridmet` | gridMET ET0, temperature and rainfall | 1-2 h |
| 10 | `s10_download_usgs_wateruse.py` | USGS public-supply water use | 0.3-3.6 GB |
| 99 | `s99_verify_downloads.py` | check every download against its manifest | minutes |

### Simulation and analysis

| Step | Script | Purpose |
| --- | --- | --- |
| 20 | `s20_gap_inventory.py` | missing values in the extracted climate files |
| 21 | `s21_building_stock.py` | roof classes per urban area, building counts per tract |
| 22 | `s22_demand_inputs.py` | occupancy, ET0 climatology, checks of the demand model |
| 23 | `s23_simulate.py` | daily tank simulations 1981-2100 for every LOCA2 member (about 1-3 min per member with 8 cores; `--ua 75664 --limit 1` for a quick test) |
| 24 | `s24_emergence.py` | design depth, storage ratios, lapse and time of emergence |
| 25 | `s25_equity_cso.py` | outcomes by SVI quartile; large-storm retention in CSO urban areas |
| 26 | `s26_subdaily.py` | hourly versus daily simulation with CONUS404 and CONUS404-PGW |
| 27 | `s27_followup.py` | stormwater performance of the water-supply design, warming steps, rainfall signal |
| 28 | `s28_transient_warming.py` | irrigation designs with the warming of each model run |
| 29 | `s29_sensitivity.py` | demand-model sensitivity (`--limit 1` for a quick test) |
| 31 | `s31_exposure.py` | buildings and residents in urban areas where the change emerges |
| 30 | `s30_figures.py` | figures and their source data (set `RWH_FIGSTYLE=nature` for the journal style) |
| 32 | `s32_export_data.py` | assemble the data archive (README, data dictionary, checksums, ZIP files) |

Each simulated member is about 0.2 GB in `results/sim/`.

## Tests

```
python -m pytest -q tests
```

* `test_rasp.py` compares the translation of the original program with outputs
  of the original `Rain.m` run in GNU Octave (stored in `tests/reference/`), and
  checks mass conservation of RASP v2 for all operating rules.
* `test_emergence.py` tests the emergence functions on synthetic series with
  known answers.
* `test_pipeline_offline.py` and `test_stage3_offline.py` run steps 6 to 8 and
  20 to 32 (all except the figures, step 30) end to end on small mock inputs.

The MATLAB files of the original program are not redistributed. To regenerate
the reference outputs, download `Rain.m` and
`Rainwater Analysis and Simulation Program (RASP).m` from
https://github.com/RainwaterHarvesting/Rainwater-Analysis-and-Simulation-Program
into `tests/matlab_original/` and run `python tests/make_reference.py`
(requires GNU Octave). `docs/RASP_port_notes.md` lists the defects found in
the original code and how RASP v2 corrects them.

## Data

The input data are public and are downloaded by steps 2 to 10. The derived
data behind the figures and tables of the article are archived separately:
see the Data availability statement of the article.

## Citation

Please cite the article and this software record (see `CITATION.cff`).

## License

MIT License (see `LICENSE`).
