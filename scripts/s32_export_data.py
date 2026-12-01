"""Step 32. Collect the derived data for the public data archive.

Copies the processed inputs, results, figure files and their source data, and
the run logs into one folder, groups them into ZIP files (Zenodo accepts at
most 100 files per record) and writes a README, a data dictionary and a file
list with SHA-256 checksums.

Raw downloads are not copied: they are public, and steps 2 to 10 document
where each one comes from. The per-member simulation files (results\\sim,
about 0.2 GB each) are left out unless --with-sim is given.

Text files from the logs folder are copied with API keys, e-mail addresses
and Windows user names replaced by placeholders.

    python scripts\\s32_export_data.py
    python scripts\\s32_export_data.py --with-sim          also archive results\\sim
    python scripts\\s32_export_data.py --out D:\\export     other destination
    python scripts\\s32_export_data.py --version v1.1      other version label

Output (default): <root>\\archive\\RWH_US_data_<version>\\
  README_data.md, DATA_DICTIONARY.csv, FILE_LIST.csv, CHECKSUMS_sha256.txt
  and one ZIP file per group (01_processed_inputs.zip, ...)
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

from common import get_logger, load_config, paths, sha256

cfg = load_config()
log = get_logger("s32_export_data", cfg)
P = paths(cfg)
R = P["results"]

# group name -> (description, list of (source folder, glob pattern, recursive))
GROUPS = {
    "01_processed_inputs": (
        "Study units and model inputs (steps 6, 21 and 22): urban areas, sampling "
        "points, census tract links, roof classes, building counts by tract, "
        "occupancy, ET0 climatology and 1981-2010 gridMET rainfall statistics",
        [(P["processed"], "*", False)]),
    "02_cmip6_warming_by_urban_area": (
        "Monthly near-surface air temperature of the CMIP6 runs downscaled by LOCA2, "
        "averaged over the sampling points of each urban area (step 7c)",
        [(P["raw"] / "cmip6_tas", "*.nc", False)]),
    "03_emergence_stepped_warming": (
        "Design depth, storage ratios, lapse and time of emergence for every "
        "member, urban area, design and indicator (step 24), with the ensemble "
        "summary and the CESM2-LENS noise check",
        [(R / "emergence", "*", False)]),
    "04_emergence_trajectories": (
        "30-year values and forced signal at the 1981-2010 design depth for every "
        "moving window (step 24), one netCDF file per member",
        [(R / "emergence" / "traj", "*.nc", False)]),
    "05_emergence_model_warming": (
        "As group 03 for the irrigation designs driven by the warming of each "
        "climate model run (step 28), with the warming of each urban area",
        [(R / "emergence_transient", "*", False)]),
    "06_sensitivity_demand_model": (
        "Demand-model sensitivity: irrigated area, ET0 temperature response and "
        "growing season (step 29)",
        [(R / "sensitivity", "*", False)]),
    "07_exposure_buildings": (
        "Buildings and residents in urban areas where the change emerges (step 31)",
        [(R / "exposure", "*", False)]),
    "08_equity_and_cso": (
        "Outcomes by census tract and SVI quartile, and large-storm retention in "
        "urban areas with combined sewer overflow outfalls (step 25)",
        [(R / "equity", "*", False), (R / "cso", "*", False)]),
    "09_hourly_vs_daily": (
        "Hourly versus daily simulation with CONUS404 and CONUS404-PGW (step 26)",
        [(R / "subdaily", "*", False)]),
    "10_additional_analyses": (
        "Stormwater performance of the water-supply design, warming steps and "
        "rainfall signal by urban area (step 27)",
        [(R / "followup", "*", False)]),
    "11_quality_checks": (
        "Quality-control tables: climate data gaps, occupancy classes, Hargreaves "
        "versus Penman-Monteith ET0, modelled and USGS outdoor water-use shares",
        [(R / "qc", "*", False)]),
    "12_figures_and_source_data": (
        "Figures as submitted (PDF, SVG, PNG) and the plotted numbers of each "
        "figure as CSV (step 30)",
        [(P["figures"] / "nature", "*", False), (P["figures"] / "nature" / "data", "*.csv", False)]),
    "13_logs": (
        "Run logs of every step, with keys, e-mail addresses and user names "
        "replaced by placeholders",
        [(P["logs"], "*", False)]),
}
SIM_GROUPS = {
    "20_sim_stepped_warming": ("Annual totals of the daily tank simulations, one netCDF "
                               "file per LOCA2 member (step 23)", [(R / "sim" / "loca2", "*.nc", False)]),
    "21_sim_model_warming": ("As group 20 for the irrigation designs with model warming "
                             "(step 28)", [(R / "sim" / "loca2_transient", "*.nc", False)]),
    "22_sim_sensitivity": ("As group 20 for the demand-model sensitivity runs (step 29)",
                           [(R / "sim" / "loca2_sensitivity", "*.nc", False)]),
}

# column descriptions used in DATA_DICTIONARY.csv
DESC = {
    "realisation": "CMIP6 variant label of the run (for example r1i1p1f1)",
    "scenario": "Shared Socioeconomic Pathway: ssp245 (SSP2-4.5) or ssp370 (SSP3-7.0)",
    "model": "CMIP6 model downscaled by LOCA2",
    "member": "LOCA2 run, model.scenario.realisation",
    "UACE20": "Census 2020 urban area code",
    "GEOID": "Census 2020 tract GEOID (11 digits)",
    "point_id": "Climate sampling point identifier",
    "design": ("Building class (SF single-family, MF multifamily, NR non-residential), roof "
               "tertile (1 small, 2 median, 3 large) and demand case: indoor = toilet flushing "
               "only; irr1_wX = indoor plus irrigation of an area equal to the roof with ET0 for "
               "X degC warming; irr1_wT = with the warming of each model run; nrF = non-residential "
               "demand equal to F times the mean 1981-2010 roof runoff"),
    "cls": "Building class: SF single-family, MF multifamily, NR non-residential",
    "rep": "Roof tertile: 1 small, 2 median, 3 large",
    "tertile": "Roof tertile index (0 small, 1 median, 2 large)",
    "indicator": ("WS water-supply reliability (yield / demand); RC runoff-capture reliability "
                  "(1 - spill / inflow); ER large-storm retention (RC on days at or above the 95th "
                  "percentile of 1981-2010 wet-day rainfall)"),
    "variant": ("Demand model: ref = main analysis; a05 = irrigated area 0.5 x roof; et15 = ET0 "
                "x (1 + 0.015 dT); fixs = growing season fixed at 1981-2010; suffix w0 = "
                "1981-2010 demand climate, wT = warming of each model run"),
    "d0_mm": "Storage depth (mm over the roof) at which the 1981-2010 30-year value reaches 0.8",
    "d0_flag": ("0 interpolated; 1 target met at the smallest simulated depth; 2 target not met at "
                "the largest simulated depth (300 mm); 3 undefined"),
    "lapse_first": "End year of the first 30-year window with a value below 0.8 at d0",
    "lapse_persistent": "End year of the window from which the value stays below 0.8 at d0",
    "lapse_sig": "As lapse_persistent, with the value below 0.8 - 2 x noise30",
    "toe": ("Time of emergence: end year of the first 30-year window in which the forced change "
            "at d0 exceeds 2 x noise30 and stays above it; empty = not emerged by 2071-2100"),
    "noise30": "Standard deviation of 30-year values from internal variability (residuals, AR(1) adjusted)",
    "sigma_annual": "Standard deviation of annual residuals about the fitted forced response",
    "r1": "Lag-1 autocorrelation of annual residuals",
    "n_eff": "Effective sample size of a 30-year window",
    "lam0_at_max_depth": "1981-2010 value at the largest simulated depth (300 mm)",
    "lam_mid": "30-year value at d0 in 2036-2065",
    "lam_late": "30-year value at d0 in 2071-2100",
    "d_mid_mm": "Depth needed to reach 0.8 in 2036-2065",
    "d_late_mm": "Depth needed to reach 0.8 in 2071-2100",
    "d_mid_flag": "As d0_flag for d_mid_mm",
    "d_late_flag": "As d0_flag for d_late_mm",
    "ratio_mid": "Storage ratio d_mid_mm / d0_mm",
    "ratio_late": "Storage ratio d_late_mm / d0_mm",
    "signal_mid": "Forced change of the 30-year value at d0, 2036-2065 minus 1981-2010",
    "signal_late": "Forced change of the 30-year value at d0, 2071-2100 minus 1981-2010",
    "frac_years_screened": "Fraction of years excluded because of missing climate data",
    "n_models": "Number of models (one run per model)",
    "d0_mm_median": "Ensemble median of d0_mm",
    "frac_target_unattainable": "Share of models with d0_flag = 2",
    "ratio_late_median": "Ensemble median of ratio_late (infinite where d_late exceeds 300 mm)",
    "frac_late_beyond_range": "Share of models with d_late beyond 300 mm",
    "ratio_late_q25": "Ensemble 25th percentile of ratio_late",
    "ratio_late_q75": "Ensemble 75th percentile of ratio_late",
    "lam_late_median": "Ensemble median of lam_late",
    "frac_emerged": "Share of models with emergence by 2071-2100",
    "toe_median": "Ensemble median time of emergence",
    "frac_lapsed": "Share of models with lapse_sig by 2071-2100",
    "lapse_median": "Ensemble median of lapse_sig",
    "frac_lapsed_raw": "Share of models with lapse_persistent by 2071-2100",
    "frac_signal_negative": "Share of models with a negative signal_late",
    "noise30_median": "Ensemble median of noise30",
    "dT_annual_c": "Annual warming (degC) relative to the run's own 1981-2010 climate",
    "dT_JJA_c": "June-August warming (degC) relative to the run's own 1981-2010 climate",
    "period": "Analysis period",
    "source": "Source of the temperature series (CMIP6 archive or LOCA2 tasmax/tasmin)",
    "n_ua": "Number of urban areas",
    "n_ua_with_design": "Number of urban areas with a defined 1981-2010 design depth",
    "ratio_median": "Median storage ratio (2071-2100 / 1981-2010 design) across urban areas",
    "ratio_p90": "90th percentile of the storage ratio across urban areas",
    "share_ratio_ge_1p25": "Share of urban areas with a storage ratio of 1.25 or more",
    "share_ua_emerged": "Share of urban areas where at least half of the models show emergence",
    "share_ua_lapsed": "Share of urban areas where at least half of the models show lapse",
    "window_end": "End year of the 30-year window",
    "criterion": "Rule for counting an urban area",
    "case": "Demand case",
    "sf_buildings": "Single-family buildings in the counted urban areas and roof tertiles",
    "mf_buildings": "Multifamily buildings in the counted urban areas and roof tertiles",
    "residents_est": "Estimated residents of those buildings",
    "share_sf_buildings": "Share of single-family buildings in the 395 urban areas",
    "depth_mm": "Storage depth (mm over the roof)",
    "svi_q": "CDC/ATSDR SVI 2022 quartile (RPL_THEMES), 1 least to 4 most vulnerable",
    "lat": "Latitude (degrees north, WGS84)",
    "lon": "Longitude (degrees east, WGS84)",
    "n_members": "Number of CESM2-LENS members",
    "sd30_across_members": "Standard deviation of the 30-year value across CESM2-LENS members",
    "noise30_residual_median": "Median noise30 estimated from the residuals of single members",
    "ratio_residual_to_lens": "noise30_residual_median / sd30_across_members",
    "warming_c": "Stepped warming applied to ET0 and the growing season (degC)",
    "d0_ws_mm": "Design depth for 0.8 water-supply reliability in 1981-2010 (mm)",
    "d0_w0_mm": "Design depth with the 1981-2010 demand climate (mm)",
    "d0_wT_mm": "Design depth with the demand of the warming step and 1981-2010 rainfall (mm)",
    "d_late_wT_mm": "Depth needed in 2071-2100 with the demand of the warming step (mm)",
    "ratio_warming_only": "d0_wT_mm / d0_w0_mm",
    "ratio_warming_and_rain": "d_late_wT_mm / d0_w0_mm",
    "n_buildings": "Number of buildings",
    "n_outfalls": "Number of CSO outfalls in the urban area",
    "annual_mm": "Annual rainfall: relative change 2071-2100 vs 1981-2010 (late / base - 1), median across models",
    "wet_day_frac": "Fraction of days with at least 1 mm: relative change 2071-2100 vs 1981-2010 (late / base - 1), median across models",
    "dry_spell_mean_d": "Mean dry-spell length: relative change 2071-2100 vs 1981-2010 (late / base - 1), median across models",
    "JJA_dry_spell_mean_d": "Mean June-August dry-spell length: relative change 2071-2100 vs 1981-2010 (late / base - 1), median across models",
    "wet_p95_mm": "95th percentile of wet-day rainfall: relative change 2071-2100 vs 1981-2010 (late / base - 1), median across models",
    "median": "Median across urban areas",
    "q25": "25th percentile across urban areas",
    "q75": "75th percentile across urban areas",
    "share_positive": "Share of urban areas with a positive value",
    "metric": "Outcome compared",
}
RULES = [
    (re.compile(r"^(WS|RC|ER)_(current|pgw)_(daily|hourly)$"),
     "{0} with {1} climate rainfall (CONUS404 or CONUS404-PGW) at the {2} step"),
    (re.compile(r"^(WS|RC|ER)_(current|pgw)_daily_minus_hourly$"),
     "{0}, daily minus hourly, {1} climate"),
    (re.compile(r"^(WS|RC|ER)_change_(daily|hourly)$"),
     "{0}, PGW minus current climate, {1} step"),
    (re.compile(r"^(WS|RC|ER)_change_error_daily$"),
     "{0}: change at the daily step minus change at the hourly step"),
    (re.compile(r"^(RC|ER)_(base|mid|late)$"),
     "{0} at the water-supply design depth in the {1} period (1981-2010, 2036-2065, 2071-2100)"),
    (re.compile(r"^(retained|inflow)_big_m3_per_bldg_yr_(base|mid|late)$"),
     "Large-storm roof runoff {0} per building and year (m3), {1} period"),
    (re.compile(r"^(DJF|MAM|JJA|SON)_mm$"), "{0} rainfall: relative change 2071-2100 vs 1981-2010 (late / base - 1), median across models"),
    (re.compile(r"^(annual|DJF|MAM|JJA|SON)_mm_(base|late)$"),
     "Mean {0} rainfall (mm per year), {1} period (1981-2010 or 2071-2100), urban-area mean of the points"),
    (re.compile(r"^(wet_day_frac|dry_spell_mean_d|JJA_dry_spell_mean_d|wet_p95_mm)_(base|late)$"),
     "{0} in the {1} period (1981-2010 or 2071-2100), urban-area mean of the points"),
]


def describe(c: str) -> str:
    if c in DESC:
        return DESC[c]
    for pat, text in RULES:
        m = pat.match(c)
        if m:
            return text.format(*m.groups())
    return ""

SECRET_PATTERNS = [
    (re.compile(r"(?i)(key=)[^&\s'\"]+"), r"\1REDACTED"),
    (re.compile(r"(?i)(api_key\s*[:=]\s*)['\"]?[^\s'\",}]+"), r"\1REDACTED"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "EMAIL_REDACTED"),
    (re.compile(r"(?i)([A-Z]:[\\/]+Users[\\/]+)[^\\/\s'\"]+"), r"\1USER"),
    (re.compile(r"(/home/|/Users/)[^/\s'\"]+"), r"\1USER"),
]
TEXT_SUFFIXES = {".log", ".txt", ".csv", ".json", ".html", ".md"}


def redact(text: str) -> str:
    for pat, rep in SECRET_PATTERNS:
        text = pat.sub(rep, text)
    return text


def collect(sources) -> list[tuple[Path, str]]:
    """(file, path inside the ZIP) for every file of a group."""
    out = []
    for folder, pattern, recursive in sources:
        if not folder.exists():
            continue
        files = folder.rglob(pattern) if recursive else folder.glob(pattern)
        for f in sorted(files):
            if f.is_file() and not f.name.endswith((".part", ".tmp")):
                base = P["root"]
                out.append((f, f.relative_to(base).as_posix()))
    return out


def describe_table(f: Path, arcname: str, rows: list):
    try:
        if f.suffix == ".parquet":
            df = pd.read_parquet(f)
        elif f.suffix == ".csv" and f.stat().st_size < 500e6:
            df = pd.read_csv(f, nrows=100000)
        else:
            return
    except Exception as e:
        log.warning("could not read %s for the data dictionary: %s", arcname, e)
        return
    for c in df.columns:
        rows.append([arcname, c, str(df[c].dtype), describe(c)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--version", default="v1.0")
    ap.add_argument("--with-sim", action="store_true")
    a = ap.parse_args()

    dest = (a.out or P["root"] / "archive") / f"RWH_US_data_{a.version}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    groups = dict(GROUPS, **(SIM_GROUPS if a.with_sim else {}))

    file_rows, dict_rows, made = [], [], []
    for name, (text, sources) in groups.items():
        files = collect(sources)
        if not files:
            log.warning("%s: no files found, group skipped", name)
            continue
        zpath = dest / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f, arc in files:
                if f.parent == P["logs"] and f.suffix.lower() in TEXT_SUFFIXES:
                    z.writestr(arc, redact(f.read_text(encoding="utf-8", errors="replace")))
                    size = None
                else:
                    z.write(f, arc)
                    size = f.stat().st_size
                    describe_table(f, arc, dict_rows)
                file_rows.append([name + ".zip", arc, size if size is not None else ""])
        made.append((name, text, len(files), zpath.stat().st_size))
        log.info("%s: %d files, %.1f MB", name, len(files), zpath.stat().st_size / 1e6)

    with open(dest / "FILE_LIST.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["zip_file", "path_in_zip", "size_bytes"])
        w.writerows(file_rows)
    with open(dest / "DATA_DICTIONARY.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "column", "type", "description"])
        w.writerows(dict_rows)
    write_readme(dest, made, a.version)
    with open(dest / "CHECKSUMS_sha256.txt", "w", encoding="utf-8") as fh:
        for f in sorted(dest.iterdir()):
            if f.name != "CHECKSUMS_sha256.txt":
                fh.write(f"{sha256(f)}  {f.name}\n")
    total = sum(f.stat().st_size for f in dest.iterdir())
    log.info("archive folder %s: %d files, %.2f GB", dest, len(list(dest.iterdir())), total / 1e9)
    if total > 50e9:
        log.warning("larger than 50 GB, the Zenodo limit per record: split it into two records")


def write_readme(dest: Path, made, version):
    lines = [
        "# Data for: Irrigation demand under warming and rainwater harvesting storage needs in US cities",
        "",
        f"Version {version}, assembled {date.today().isoformat()}.",
        "",
        "Author: Nasrin Alamdari, Department of Civil and Environmental Engineering, "
        "FAMU-FSU College of Engineering, Tallahassee, FL, USA.",
        "",
        "These files are the derived data behind the results and figures of the article. "
        "They were produced with the code in the companion software record "
        "(scripts s00 to s32); the step that writes each file is named in the "
        "descriptions below and in the header of the corresponding script.",
        "",
        "## Contents",
        "",
        "| File | Contents | Files inside | Size (MB) |",
        "| --- | --- | --- | --- |",
    ]
    for name, text, n, size in made:
        lines.append(f"| {name}.zip | {text} | {n} | {size / 1e6:.1f} |")
    lines += [
        "",
        "FILE_LIST.csv lists every file inside the ZIP files. DATA_DICTIONARY.csv lists the "
        "columns of every table with a short description where the column is shared across "
        "tables; other columns are described in the header of the script that writes the table. "
        "CHECKSUMS_sha256.txt holds the SHA-256 checksum of every file in this record.",
        "",
        "## Conventions",
        "",
        "* Storage is expressed as depth over the roof in mm (tank volume = depth x roof area).",
        "* The design depth d0 is the depth at which the 1981-2010 30-year reliability reaches 0.8; "
        "the storage ratio is the depth needed in 2071-2100 divided by d0.",
        "* Years label the end of a 30-year window unless stated otherwise.",
        "* Urban areas are Census 2020 urban areas (UACE20) with at least 50,000 residents; "
        "tracts are Census tracts (GEOID).",
        "* Tables are Apache Parquet or CSV; gridded and per-member series are netCDF-4.",
        "",
        "## Source data",
        "",
        "The raw inputs are public and are not redistributed here. The download scripts "
        "(steps 2 to 10 of the code) retrieve them from the providers: LOCA2 downscaled CMIP6 "
        "and CONUS404 / CONUS404-PGW (USGS Open Storage Network), gridMET, CMIP6 monthly "
        "temperature (Pangeo CMIP6 archive on Google Cloud), USA Structures (FEMA), Census 2020 "
        "urban areas and tracts and ACS 2018-2022 5-year estimates (US Census Bureau), CDC/ATSDR "
        "SVI 2022, USGS public-supply water use and EPA combined sewer overflow outfalls. "
        "Users of these files should also cite those sources as listed in the article.",
        "",
        "## License",
        "",
        "Creative Commons Attribution 4.0 International (CC BY 4.0).",
        "",
    ]
    (dest / "README_data.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
