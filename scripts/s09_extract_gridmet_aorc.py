"""Step 9 (supporting data). Observation-based series at the study points.

gridMET (daily, 1/24 degree, 1979-present), read point by point through the
University of Idaho THREDDS OPeNDAP service, so only the requested cells are
transferred:
  pet   grass reference ET (FAO-56 Penman-Monteith), mm
  tmmx  daily maximum temperature, K
  tmmn  daily minimum temperature, K
  pr    precipitation, mm
Used to test the temperature-only Hargreaves method that must be applied to
LOCA2 (which provides only pr, tasmax, tasmin) against Penman-Monteith ET, and
to compare LOCA2 historical statistics with an independent gridded record.
(The gridMET zarr store on OSN is chunked 2,190 days x 150 x 150 in float64,
which would require about 100 GB per variable for point extraction.)

AORC v1.1 (hourly, ~1 km, 1979-present; s3://noaa-nws-aorc-v1-1-1km/<year>.zarr
on AWS, variable APCP_surface), optional: observation-based hourly
precipitation used to evaluate CONUS404 hourly intensity statistics.

    python scripts\\s09_extract_gridmet_aorc.py gridmet
    python scripts\\s09_extract_gridmet_aorc.py gridmet --points-per-ua 0   (all points)
    python scripts\\s09_extract_gridmet_aorc.py aorc --points-per-ua 1 --years 1981 2010 --dry-run
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import xarray as xr

from common import get_logger, load_config, paths
from extract_points import chunk_transfer_estimate, nearest_regular, open_store

cfg = load_config()
log = get_logger("s09_extract_gridmet_aorc", cfg)
P = paths(cfg)



def gridmet_opendap(pts, years):
    """Point series from the gridMET THREDDS aggregations, one request per
    point and variable, with retries and per-point checkpoints."""
    base = cfg["gridmet"]["opendap"]
    out_dir = P["gridmet"]
    out_dir.mkdir(parents=True, exist_ok=True)
    y0, y1 = years or (1979, 2025)
    for short, vname in cfg["gridmet"]["variables"].items():
        out = out_dir / f"gridmet_{short}_{y0}_{y1}.nc"
        if out.exists():
            log.info("%s exists", out.name)
            continue
        url = f"{base}/agg_met_{short}_1979_CurrentYear_CONUS.nc"
        ds = xr.open_dataset(url, engine="netcdf4")
        tdim = "day" if "day" in ds.dims else "time"
        il = nearest_regular(ds["lat"].values, pts.lat.to_numpy(), 0.03)
        jl = nearest_regular(ds["lon"].values, pts.lon.to_numpy(), 0.03)
        tsel = ds[tdim].sel({tdim: slice(f"{y0}-01-01", f"{y1}-12-31")})
        ck = P["interim"] / "gridmet_ck" / short
        ck.mkdir(parents=True, exist_ok=True)
        for k, pid in enumerate(pts.point_id):
            f = ck / f"{pid}.npy"
            if f.exists():
                continue
            for attempt in range(6):
                try:
                    v = ds[vname].isel(lat=int(il[k]), lon=int(jl[k])).sel(
                        {tdim: slice(f"{y0}-01-01", f"{y1}-12-31")}).values
                    break
                except Exception as e:  # noqa: BLE001
                    log.warning("%s %s attempt %d: %s", short, pid, attempt + 1, e)
                    time.sleep(10 * (attempt + 1))
                    ds = xr.open_dataset(url, engine="netcdf4")
            else:
                raise RuntimeError(f"gridMET {short} failed for {pid}")
            np.save(f, v.astype("float32"))
            if k % 50 == 0:
                log.info("%s: %d / %d points", short, k + 1, len(pts))
        arr = np.stack([np.load(ck / f"{p}.npy") for p in pts.point_id], axis=1)
        da = xr.DataArray(arr, dims=("time", "point"),
                          coords={"time": tsel.values, "point": pts.point_id.to_numpy(),
                                  "cell_lat": ("point", ds["lat"].values[il]),
                                  "cell_lon": ("point", ds["lon"].values[jl])},
                          name=short, attrs={"units": ds[vname].attrs.get("units", ""),
                                             "source": url})
        da.to_dataset().to_netcdf(out, encoding={short: {"zlib": True, "complevel": 4}})
        log.info("%s written: %s, NaN fraction %.4f", out.name, arr.shape,
                 float(np.isnan(arr).mean()))


def load_points(n_per_ua):
    pts = pd.read_parquet(P["processed"] / "study_points.parquet")
    if n_per_ua:
        pts = pts.groupby("UACE20").head(n_per_ua)
    return pts.reset_index(drop=True)


def spatial_dims(da):
    lat = next(d for d in da.dims if d.lower() in ("lat", "latitude", "y"))
    lon = next(d for d in da.dims if d.lower() in ("lon", "longitude", "x"))
    tdim = next(d for d in da.dims if d not in (lat, lon))
    return lat, lon, tdim


def extract_year_files(ds, var, pts, out_dir, years, tol, dry):
    da = ds[var]
    la, lo, td = spatial_dims(da)
    lonv = ds[lo].values
    plon = pts.lon.to_numpy() if lonv.min() < 0 else np.mod(pts.lon.to_numpy(), 360)
    il = nearest_regular(ds[la].values, pts.lat.to_numpy(), tol)
    jl = nearest_regular(lonv, plon, tol)
    est = chunk_transfer_estimate(da, {la: il, lo: jl})
    log.info("%s: %s", var, json.dumps(est))
    if dry:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    yrs = np.unique(ds[td].dt.year.values)
    if years:
        yrs = yrs[(yrs >= years[0]) & (yrs <= years[1])]
    for yr in yrs:
        out = out_dir / f"{var}_{yr}.nc"
        if out.exists():
            continue
        sub = da.sel({td: str(yr)}).isel({la: xr.DataArray(il, dims="point"),
                                         lo: xr.DataArray(jl, dims="point")})
        res = sub.load().astype("float32")
        res = res.drop_vars([c for c in res.coords if c != td]).assign_coords(
            point=("point", pts.point_id.to_numpy()))
        if td != "time":
            res = res.rename({td: "time"})
        dso = res.to_dataset(name=var)
        dso.attrs["units"] = str(da.attrs.get("units", ""))
        tmp = out.with_suffix(".tmp.nc")
        dso.to_netcdf(tmp, encoding={var: {"zlib": True, "complevel": 4}})
        tmp.replace(out)
        log.info("%s %d written (NaN fraction %.4f)", var, yr,
                 float(dso[var].isnull().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["gridmet", "aorc"])
    ap.add_argument("--points-per-ua", type=int, default=1)
    ap.add_argument("--years", nargs=2, type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pts = load_points(a.points_per_ua)
    log.info("%s: %d points", a.dataset, len(pts))
    if a.dataset == "gridmet":
        if a.dry_run:
            log.info("gridMET: %d points x %d variables = %d OPeNDAP requests",
                     len(pts), len(cfg["gridmet"]["variables"]),
                     len(pts) * len(cfg["gridmet"]["variables"]))
            return
        gridmet_opendap(pts, a.years)
    else:
        y0, y1 = a.years or cfg["aorc"]["years"]
        for yr in range(y0, y1 + 1):
            url = f"s3://noaa-nws-aorc-v1-1-1km/{yr}.zarr"
            ds = open_store(url, None)
            if yr == y0:
                log.info("AORC %d dims %s vars %s", yr, dict(ds.sizes), list(ds.data_vars))
            extract_year_files(ds, "APCP_surface", pts, P["aorc"], [yr, yr], 0.01,
                               a.dry_run)
            if a.dry_run:
                break


if __name__ == "__main__":
    main()
