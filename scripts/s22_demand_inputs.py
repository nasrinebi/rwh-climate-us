"""Stage 3, step 22. Inputs for water demand.

1. Occupancy per building (urban area and tract): persons per single-family and
   per multifamily building, from ACS household size, occupancy and units in
   structure, divided by the number of footprints of that class.
2. Reference ET and growing season per urban area: 1981-2010 day-of-year
   climatology of gridMET grass reference ET (FAO-56 Penman-Monteith) and mean
   temperature, smoothed with a 31-day circular window.
3. Check of the Hargreaves temperature method against gridMET Penman-Monteith
   ET (daily correlation and annual bias per urban area). The warming steps
   scale ET0 by the Hargreaves temperature term (T + 17.8), so this check shows
   whether temperature is a defensible driver of ET0 in each region.
4. Check of the irrigation model against the USGS public-supply seasonal
   signal: outdoor share of public-supply use (months above the Dec-Feb mean)
   versus the modelled irrigation share for a single-family building with
   irrigated area equal to roof area, driven by observed gridMET rainfall.

    python scripts\\s22_demand_inputs.py

Outputs (data\\processed and results\\qc):
  ua_occupancy.parquet, tract_occupancy.parquet, ua_et0_climatology.parquet,
  point_baseline_gridmet.parquet (1981-2010 mean rainfall and wet-day 95th pct),
  qc\\hargreaves_vs_pm.csv, qc\\usgs_outdoor_share.csv
"""
from __future__ import annotations

import sys
import re
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from common import CODE_DIR, get_logger, load_config, paths

sys.path.insert(0, str(CODE_DIR))
from rasp import model  # noqa: E402

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s22_demand_inputs", cfg)
P = paths(cfg)
SF_UNITS = ["units_1_detached", "units_1_attached", "units_mobile"]
MF_UNITS = ["units_2", "units_3_4", "units_5_9", "units_10_19", "units_20_49", "units_50_plus"]


def occupancy():
    acs = pd.read_parquet(P["acs"] / f"acs5_{cfg['census']['acs_year']}_tract.parquet")
    tua = pd.read_parquet(P["processed"] / "tract_urban_area.parquet")[["GEOID", "UACE20"]]
    tb = pd.read_parquet(P["processed"] / "tract_buildings.parquet")
    a = acs.merge(tua, on="GEOID", how="left")
    a["hh_pop"] = a["avg_household_size"] * a["households"]
    a["u_sf"] = a[SF_UNITS].sum(axis=1)
    a["u_mf"] = a[MF_UNITS].sum(axis=1)
    cl = ["SF", "MF", "NR", "XX"]
    out = {}
    for level, key in (("tract", "GEOID"), ("ua", "UACE20")):
        g = a.dropna(subset=[key]).groupby(key)[["pop_total", "hh_pop", "households",
                                                 "units_total", "u_sf", "u_mf"]].sum()
        b = tb.groupby([key, "cls"])["n"].sum().unstack(fill_value=0).reindex(columns=cl, fill_value=0)
        r = (tb.groupby([key, "cls"])["roof_m2"].sum().unstack(fill_value=0)
             .reindex(columns=cl, fill_value=0).add_prefix("roof_m2_"))
        g = g.join(b, how="left").join(r, how="left").fillna(0.0)
        hh = g.hh_pop / g.households.replace(0, np.nan)
        occ = g.households / g.units_total.replace(0, np.nan)
        g["persons_per_hh"] = hh
        g["occupied_share"] = occ
        g["sf_units_per_bldg"] = g.u_sf / g.SF.replace(0, np.nan)
        g["mf_units_per_bldg"] = g.u_mf / g.MF.replace(0, np.nan)
        # single-family: persons per building (independent of footprint size);
        # multifamily: persons per m2 of footprint, so a larger MF footprint
        # houses proportionally more residents
        g["persons_per_SF_acs_units"] = hh * occ * g.sf_units_per_bldg
        g["persons_per_SF_per_dwelling"] = hh * occ
        g["persons_per_SF"] = g[f"persons_per_SF_{S3['demand'].get('sf_persons', 'per_dwelling')}"]
        g["persons_per_MF"] = hh * occ * g.mf_units_per_bldg
        g["persons_per_m2_MF"] = hh * occ * g.u_mf / g.roof_m2_MF.replace(0, np.nan)
        out[level] = g.reset_index()
    ua = out["ua"]
    ua.to_parquet(P["processed"] / "ua_occupancy.parquet", index=False)
    out["tract"].to_parquet(P["processed"] / "tract_occupancy.parquet", index=False)
    log.info("urban-area occupancy (median [5th-95th pct]): persons/hh %.2f [%.2f-%.2f], "
             "SF units/footprint %.2f [%.2f-%.2f], persons/SF %.2f, persons/MF %.1f [%.1f-%.1f]",
             ua.persons_per_hh.median(), *ua.persons_per_hh.quantile([.05, .95]),
             ua.sf_units_per_bldg.median(), *ua.sf_units_per_bldg.quantile([.05, .95]),
             ua.persons_per_SF_acs_units.median(), ua.persons_per_MF.median(),
             *ua.persons_per_MF.quantile([.05, .95]))
    log.info("persons per SF building used in the simulations (%s): median %.2f [%.2f-%.2f]",
             S3["demand"].get("sf_persons", "per_dwelling"), *ua.persons_per_SF.quantile([.5, .05, .95]))
    log.info("multifamily residents per 100 m2 of footprint: median %.2f [%.2f-%.2f]",
             *(100 * ua.persons_per_m2_MF.quantile([.5, .05, .95])))
    return ua


def doy365(times: pd.DatetimeIndex) -> np.ndarray:
    """Day of year 1..365; 29 February is merged with 28 February."""
    d = times.dayofyear.to_numpy().copy()
    leap = times.is_leap_year
    d[leap & (d >= 60)] -= 1
    return d


def smooth_circ(x: np.ndarray, w: int = 31) -> np.ndarray:
    k = np.ones(w) / w
    xx = np.concatenate([x[-w:], x, x[:w]])
    return np.convolve(xx, k, mode="same")[w:-w]


def extraterrestrial_mm(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    """FAO-56 eq. 21 extraterrestrial radiation, as evaporation equivalent (mm/d)."""
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec)
                                            + np.cos(phi) * np.cos(dec) * np.sin(ws))
    return 0.408 * ra


def climate_inputs(ua_occ):
    gm = {}
    for short in ("pet", "tmmx", "tmmn", "pr"):
        f = sorted(P["gridmet"].glob(f"gridmet_{short}_*.nc"))
        if not f:
            raise FileNotFoundError(f"gridMET {short} file missing in {P['gridmet']}")
        gm[short] = xr.open_dataset(f[0])[short]
    pts = pd.read_parquet(P["processed"] / "study_points.parquet").set_index("point_id")
    b0, b1 = S3["periods"]["baseline"]
    t = pd.DatetimeIndex(gm["pet"].time.values)
    sel = (t.year >= b0) & (t.year <= b1)
    doy = doy365(t)
    rc = pd.read_parquet(P["processed"] / "roof_classes.parquet")
    sf_roof = rc[rc.cls == "SF"].set_index("UACE20").rep2_m2
    rows, val, irr_chk, base = [], [], [], []
    pct = S3["events"]["large_storm_percentile"]
    d = S3["demand"]
    for pid in gm["pet"].point.values.astype(str):
        ua = pts.loc[pid, "UACE20"]
        lat = float(pts.loc[pid, "lat"])
        pet = gm["pet"].sel(point=pid).values.astype(float)
        tx = gm["tmmx"].sel(point=pid).values.astype(float) - 273.15
        tn = gm["tmmn"].sel(point=pid).values.astype(float) - 273.15
        pr = gm["pr"].sel(point=pid).values.astype(float)
        tm = (tx + tn) / 2
        clim_et = smooth_circ(pd.Series(pet[sel]).groupby(doy[sel]).mean()
                              .reindex(range(1, 366)).interpolate().to_numpy())
        clim_tm = smooth_circ(pd.Series(tm[sel]).groupby(doy[sel]).mean()
                              .reindex(range(1, 366)).interpolate().to_numpy())
        season = clim_tm >= d["growing_season_tmean_c"]
        pb = pr[sel]
        wet = pb[np.isfinite(pb) & (pb >= 1.0)]
        base.append({"UACE20": ua, "point_id": pid, "pr_mean_mm_d": float(np.nanmean(pb)),
                     "big_mm": float(np.percentile(wet, pct)) if wet.size else np.nan,
                     "pet_mm_yr": float(np.nansum(pet[sel]) / (b1 - b0 + 1))})
        rows.append(pd.DataFrame({"UACE20": ua, "point_id": pid, "doy": np.arange(1, 366),
                                  "et0_mm": clim_et, "tmean_c": clim_tm, "season": season}))
        # Hargreaves vs Penman-Monteith (gridMET), baseline years
        ra = extraterrestrial_mm(lat, doy)
        hg = 0.0023 * ra * (tm + 17.8) * np.sqrt(np.clip(tx - tn, 0, None))
        ok = sel & np.isfinite(pet) & np.isfinite(hg)
        yrs = (b1 - b0 + 1)
        val.append({"UACE20": ua, "point_id": pid, "lat": lat,
                    "pm_mm_yr": pet[ok].sum() / yrs, "hargreaves_mm_yr": hg[ok].sum() / yrs,
                    "bias_pct": 100 * (hg[ok].sum() / pet[ok].sum() - 1),
                    "r_daily": float(np.corrcoef(pet[ok], hg[ok])[0, 1]),
                    "r_daily_anomaly": float(np.corrcoef(
                        pet[ok] - clim_et[doy[ok] - 1], hg[ok] - np.interp(
                            doy[ok], np.arange(1, 366),
                            smooth_circ(pd.Series(hg[ok]).groupby(doy[ok]).mean()
                                        .reindex(range(1, 366)).interpolate().to_numpy())))[0, 1])})
        # modelled irrigation share with observed rainfall (SF building, irrigated area = roof)
        et0_series = clim_et[doy - 1]
        irr = model.soil_irrigation_mm(np.where(sel, pr, np.nan), et0_series,
                                       season[doy - 1], d["landscape_kc"],
                                       d["soil_capacity_mm"], d["irrigation_efficiency"])
        occ = ua_occ.set_index("UACE20").reindex([ua])
        persons = float(occ.persons_per_SF.iloc[0]) if len(occ) else np.nan
        roof = float(sf_roof.get(ua, np.nan))
        indoor = persons * d["toilet_lpcd"] / 1000 * 365
        irr_v = roof * irr.sum() / yrs / 1000
        irr_chk.append({"UACE20": ua, "irrigation_mm_yr": irr.sum() / yrs,
                        "season_days": int(season.sum()),
                        "median_SF_roof_m2": roof, "persons_per_SF": persons,
                        "irrigation_share_vs_toilet": irr_v / (irr_v + indoor)})
    clim = pd.concat(rows, ignore_index=True)
    pd.DataFrame(base).to_parquet(P["processed"] / "point_baseline_gridmet.parquet", index=False)
    clim.to_parquet(P["processed"] / "ua_et0_climatology.parquet", index=False)
    v = pd.DataFrame(val)
    (P["results"] / "qc").mkdir(parents=True, exist_ok=True)
    v.to_csv(P["results"] / "qc" / "hargreaves_vs_pm.csv", index=False)
    log.info("Hargreaves vs gridMET PM: annual bias median %.1f%% [5th-95th %.1f to %.1f], "
             "daily r median %.2f, daily anomaly r median %.2f",
             v.bias_pct.median(), *v.bias_pct.quantile([.05, .95]), v.r_daily.median(),
             v.r_daily_anomaly.median())
    return pd.DataFrame(irr_chk).groupby("UACE20").mean(numeric_only=True).reset_index()


def _month_of(q: pd.DataFrame) -> pd.Series:
    cols = {c.lower(): c for c in q.columns}
    for k in ("date", "datetime", "time", "yearmonth"):
        if k in cols:
            return pd.to_datetime(q[cols[k]].astype(str)).dt.month
    if "month" in cols:
        return pd.to_numeric(q[cols["month"]], errors="coerce")
    raise KeyError(f"no date or month column in the water-use table: {list(q.columns)[:6]}")


def vector_source(path: Path) -> tuple[str, str | None]:
    """GDAL path and layer for HUC12 boundaries given as a .shp, a .gdb folder,
    or a .zip holding either (also inside sub-folders of the zip)."""
    import pyogrio
    if path.suffix.lower() == ".zip":
        names = zipfile.ZipFile(path).namelist()
        base = f"/vsizip/{path.as_posix()}"
        shp = [n for n in names if n.lower().endswith(".shp")]
        shp = [n for n in shp if "12" in Path(n).stem] or shp
        gdb = sorted({m.group(1) for n in names
                      if (m := re.match(r"(.*?\.gdb)/", n, flags=re.IGNORECASE))})
        if shp:
            src = f"{base}/{shp[0]}"
        elif gdb:
            src = f"{base}/{gdb[0]}"
        else:
            raise FileNotFoundError(f"{path.name} holds no .shp or .gdb; first entries: {names[:10]}")
    else:
        src = str(path)
    layers = [str(x[0]) for x in pyogrio.list_layers(src)]
    hu12 = [x for x in layers if re.search(r"hu_?c?12", x, flags=re.IGNORECASE)]
    layer = hu12[0] if hu12 else (layers[0] if len(layers) else None)
    log.info("HUC12 boundaries: %s, layer %s (layers in source: %s)", src, layer, layers[:8])
    return src, layer


def usgs_outdoor_share(irr_chk: pd.DataFrame):
    d = P["usgs_wateruse"]
    csv = sorted(d.rglob("PS_HUC12_Tot*.csv"))
    wbd = sorted(list(d.rglob("*WBD*HUC12*.zip")) + list(d.rglob("*WBD*HUC12*.shp"))
                 + [x for x in d.rglob("*.gdb") if x.is_dir()])
    if not (csv and wbd):
        log.warning("USGS public-supply table or WBD HUC12 boundaries not found in %s; "
                    "outdoor-share check skipped", d)
        return
    csv, wbd = csv[0], wbd[0]
    src, layer = vector_source(wbd)
    info = __import__("pyogrio").read_info(src, layer=layer)
    hcol = next((c for c in info["fields"] if c.lower() in ("huc12", "huc_12")), None)
    if hcol is None:
        raise KeyError(f"no HUC12 field in {src}; fields: {list(info['fields'])}")
    w = gpd.read_file(src, layer=layer, columns=[hcol], engine="pyogrio")
    w["geometry"] = w.representative_point()
    ua = gpd.read_parquet(P["processed"] / "urban_areas.parquet")[["UACE20", "geometry"]]
    j = gpd.sjoin(w.to_crs(ua.crs), ua, how="inner", predicate="within")
    j[hcol] = j[hcol].astype(str).str.zfill(12)
    head = pd.read_csv(csv, nrows=0).columns
    want = set(j[hcol])
    keep = [c for c in head if str(c).strip().isdigit() and str(c).strip().zfill(12) in want]
    tcols = [c for c in head if not str(c).strip().isdigit()]
    q = pd.read_csv(csv, usecols=tcols + keep)
    month = _month_of(q)
    log.info("water-use table %s: %d rows, %d HUC12 columns inside study urban areas",
             csv.name, len(q), len(keep))
    rows = []
    for u, g in j.groupby("UACE20"):
        hs = set(g[hcol])
        cols = [c for c in keep if str(c).strip().zfill(12) in hs]
        if not cols:
            continue
        s_ = q[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        m = s_.groupby(month).mean()
        if not set([12, 1, 2, 6, 7, 8]) <= set(m.index):
            continue
        winter = m.loc[[12, 1, 2]].mean()
        out_share = float((m - winter).clip(lower=0).sum() / m.sum()) if m.sum() > 0 else np.nan
        rows.append({"UACE20": u, "n_huc12": len(cols), "usgs_outdoor_share": out_share,
                     "summer_winter_ratio": float(m.loc[[6, 7, 8]].mean() / winter)
                     if winter > 0 else np.nan})
    r = pd.DataFrame(rows, columns=["UACE20", "n_huc12", "usgs_outdoor_share", "summer_winter_ratio"])
    r = r.merge(irr_chk, on="UACE20", how="outer")
    r.to_csv(P["results"] / "qc" / "usgs_outdoor_share.csv", index=False)
    # The USGS share is the summer excess over the Dec-Feb mean, as a share of all
    # public-supply use; the model gives irrigation depth. Only their ranks across
    # urban areas are compared. Where the growing season covers the whole year,
    # irrigation also occurs in winter and the summer-excess share is not a
    # measure of outdoor use, so those urban areas are reported separately.
    ok = r.dropna(subset=["usgs_outdoor_share", "irrigation_mm_yr"])
    for lab, m in (("all", ok.index == ok.index),
                   ("season < 365 d", ok.season_days < 365),
                   ("season = 365 d", ok.season_days >= 365)):
        x = ok[m]
        if len(x) > 5:
            log.info("USGS summer-excess share vs modelled irrigation depth, %s: Spearman r = %.2f "
                     "(n = %d urban areas; medians %.3f and %.0f mm/yr)", lab,
                     x[["usgs_outdoor_share", "irrigation_mm_yr"]].corr("spearman").iloc[0, 1],
                     len(x), x.usgs_outdoor_share.median(), x.irrigation_mm_yr.median())


def main():
    ua_occ = occupancy()
    irr_chk = climate_inputs(ua_occ)
    irr_chk.to_csv(P["results"] / "qc" / "modelled_outdoor_share.csv", index=False)
    try:
        usgs_outdoor_share(irr_chk)
    except Exception as e:  # the check is optional; the demand inputs above are complete
        log.error("USGS outdoor-share check failed: %s: %s", type(e).__name__, e)
        log.error("the demand inputs were written and are complete; only this check failed")
    log.info("done")


if __name__ == "__main__":
    main()
