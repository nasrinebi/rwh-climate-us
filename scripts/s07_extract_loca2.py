"""Step 7. Extract daily CMIP6-LOCA2 precipitation and temperature at the study
points (historical 1950-2014 and SSP2-4.5, SSP3-7.0, SSP5-8.5 for 2015-2100).

Source: USGS Geo Data Portal zarr stores on the Open Storage Network
  s3://mdmf/gdp/LOCA2/CMIP6-LOCA2.historical.daily.zarr/   (108 members)
  s3://mdmf/gdp/LOCA2/CMIP6-LOCA2.future.daily.zarr/       (221 members)
Variables pr (mm d-1), tasmax and tasmin (degC); grid 1/16 degree.

Always run a dry run first; it prints the chunk layout and the volume that
must be read, without downloading data:
    python scripts\\s07_extract_loca2.py --dry-run
Then, for example:
    python scripts\\s07_extract_loca2.py --period historical
    python scripts\\s07_extract_loca2.py --period future --scenarios ssp245 ssp370
    python scripts\\s07_extract_loca2.py --members first      (one member per model)
    python scripts\\s07_extract_loca2.py --vars pr --members first --scenarios ssp245 ssp370
    python scripts\\s07_extract_loca2.py --vars pr --models CESM2-LENS --members all --scenarios ssp370

Cost: the store is chunked (1 member, 468 days, 158 lat, 118 lon), so every
member and variable requires reading most of the national field; run
s01b_measure_transfer.py first to see the volume and time of each option.

Outputs: data\\raw\\loca2\\<period>\\<var>\\<model>.<experiment>.<member>.nc
         data\\raw\\loca2\\loca2_point_index.csv  (grid cell used for each point)
Interrupted runs resume: finished files are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import get_logger, load_config, paths, run_with_network_retry
from extract_points import (check_netcdf, chunk_transfer_estimate,
                            nearest_regular, open_store)

cfg = load_config()
log = get_logger("s07_extract_loca2", cfg)
P = paths(cfg)


def parse_ensemble(ens: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"name": np.asarray(ens).astype(str)})
    parts = df["name"].str.split(".", expand=True)
    df["model"], df["exp"], df["member"] = parts[0], parts[1], parts[2]
    df["r"] = df.member.str.extract(r"r(\d+)i", expand=False).astype(int)
    return df


def choose_members(ens: np.ndarray, how: str, scenarios: list[str] | None,
                   models: list[str] | None = None, hist_ens: np.ndarray | None = None
                   ) -> list[int]:
    """Indices of the ensemble members to extract.

    how="first": for each model and scenario, the lowest-numbered realisation
    that also exists in the historical store, so that every future series can
    be joined to its own historical run. The historical store selects the
    union of those realisations."""
    df = parse_ensemble(ens)
    if models:
        df = df[df.model.isin(models)]
    if scenarios:
        df = df[df.exp.isin(scenarios + ["historical"])]
    if how == "all":
        return df.index.tolist()
    if hist_ens is None:  # selecting from the historical store itself
        return df.sort_values(["model", "r"]).groupby("model").head(1).index.tolist()
    hist = parse_ensemble(hist_ens)
    keep = []
    for (model, exp), g in df.groupby(["model", "exp"]):
        ok = g[g.member.isin(hist.loc[hist.model == model, "member"])]
        g = ok if len(ok) else g
        keep.append(g.sort_values("r").index[0])
    return keep


def first_member_names(hist_ens, fut_ens, scenarios, models):
    """(historical indices, future indices) for how="first", consistent members."""
    fut_idx = choose_members(fut_ens, "first", scenarios, models, hist_ens)
    fut = parse_ensemble(fut_ens).loc[fut_idx]
    hist = parse_ensemble(hist_ens)
    pairs = set(zip(fut.model, fut.member))
    hist_idx = hist.index[[(m, r) in pairs for m, r in zip(hist.model, hist.member)]].tolist()
    return hist_idx, fut_idx


def fix_coastal(ds, var, ilat, ilon, points):
    """Move points whose LOCA2 cell is missing (water) to the nearest valid cell."""
    da = ds[var].isel(ensemble=0, time=0)
    v = da.isel(lat=xr.DataArray(ilat, dims="p"), lon=xr.DataArray(ilon, dims="p")).values
    bad = np.where(~np.isfinite(v))[0]
    for b in bad:
        i0, j0 = ilat[b], ilon[b]
        win = da.isel(lat=slice(max(0, i0 - 4), i0 + 5),
                      lon=slice(max(0, j0 - 4), j0 + 5)).values
        ii, jj = np.where(np.isfinite(win))
        if ii.size == 0:
            raise RuntimeError(f"no valid LOCA2 cell near {points.point_id.iat[b]}")
        k = np.argmin((ii + max(0, i0 - 4) - i0) ** 2 + (jj + max(0, j0 - 4) - j0) ** 2)
        ilat[b], ilon[b] = ii[k] + max(0, i0 - 4), jj[k] + max(0, j0 - 4)
    log.info("points moved off missing (water) cells: %d", len(bad))
    return ilat, ilon, bad


def to_standard_units(da: xr.DataArray) -> xr.DataArray:
    u = str(da.attrs.get("units", "")).strip()
    if da.name == "pr" and u in ("kg m-2 s-1", "kg/m2/s"):
        da = da * 86400.0
        da.attrs["units"] = "mm d-1"
    if da.name in ("tasmax", "tasmin") and u in ("K", "kelvin"):
        da = da - 273.15
        da.attrs["units"] = "degC"
    return da


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["historical", "future", "both"], default="both")
    ap.add_argument("--vars", nargs="*", default=cfg["loca2"]["variables"])
    ap.add_argument("--scenarios", nargs="*", default=cfg["loca2"]["scenarios"])
    ap.add_argument("--members", choices=["all", "first"], default=cfg["loca2"]["members"])
    ap.add_argument("--models", nargs="*", default=[],
                    help="limit to these models, e.g. CESM2-LENS (default: all 27)")
    ap.add_argument("--hist-start-year", type=int,
                    default=cfg["loca2"].get("hist_start_year", 1950),
                    help="first historical year to extract (1981 roughly halves the "
                         "historical download)")
    ap.add_argument("--max-points", type=int, default=0, help="testing only")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--store-historical", default=cfg["loca2"]["store_historical"])
    ap.add_argument("--store-future", default=cfg["loca2"]["store_future"])
    ap.add_argument("--time-block", type=int, default=0,
                    help="days per read; default = time chunk length x 4")
    a = ap.parse_args()

    pts = pd.read_parquet(P["processed"] / "study_points.parquet")
    if a.max_points:
        pts = pts.head(a.max_points)
    periods = ["historical", "future"] if a.period == "both" else [a.period]
    stores = {"historical": a.store_historical, "future": a.store_future}
    out_root = P["loca2"]
    index_csv = out_root / "loca2_point_index.csv"

    for per in periods:
        ds = open_store(stores[per], cfg["osn_endpoint"])
        log.info("%s store: dims %s", per, dict(ds.sizes))
        lon360 = np.mod(pts.lon.to_numpy(), 360.0)
        ilat = nearest_regular(ds.lat.values, pts.lat.to_numpy(), tol=0.04)
        ilon = nearest_regular(ds.lon.values, lon360, tol=0.04)
        if index_csv.exists():
            idx = pd.read_csv(index_csv).set_index("point_id").loc[pts.point_id]
            ilat, ilon = idx.ilat.to_numpy(), idx.ilon.to_numpy()
        elif not a.dry_run:
            ilat, ilon, moved = fix_coastal(ds, "pr", ilat, ilon, pts)
            out_root.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"point_id": pts.point_id, "ilat": ilat, "ilon": ilon,
                          "cell_lat": ds.lat.values[ilat],
                          "cell_lon": ds.lon.values[ilon] - 360.0,
                          "moved_off_water": np.isin(np.arange(len(pts)), moved)}
                         ).to_csv(index_csv, index=False)
        if a.members == "first":
            hist_ens = open_store(stores["historical"], cfg["osn_endpoint"]).ensemble.values
            fut_ens = open_store(stores["future"], cfg["osn_endpoint"]).ensemble.values
            h_idx, f_idx = first_member_names(hist_ens, fut_ens, a.scenarios, a.models)
            members = h_idx if per == "historical" else f_idx
            hp = parse_ensemble(hist_ens).loc[h_idx]
            fp = parse_ensemble(fut_ens).loc[f_idx]
            orphan = fp[[(mm, rr) not in set(zip(hp.model, hp.member))
                         for mm, rr in zip(fp.model, fp.member)]]
            if len(orphan):
                log.warning("future members without a matching historical run: %s",
                            orphan.name.tolist())
        else:
            members = choose_members(ds.ensemble.values, "all", a.scenarios, a.models)
        sel_names = [str(ds.ensemble.values[m]) for m in members]
        out_root.mkdir(parents=True, exist_ok=True)
        pd.Series(sel_names, name="member").to_csv(out_root / f"selected_members_{per}.csv",
                                                   index=False)
        log.info("%s: %d members selected of %d", per, len(members), ds.sizes["ensemble"])

        for var in a.vars:
            da = ds[var]
            if per == "historical" and a.hist_start_year > 1950:
                da = da.sel(time=slice(f"{a.hist_start_year}-01-01", None))
            est = chunk_transfer_estimate(da, {"lat": ilat, "lon": ilon},
                                          {"ensemble": np.array(members)})
            log.info("%s %s: %s", per, var, json.dumps(est))
            if a.dry_run:
                continue
            csz = est["chunks"]
            tblock = a.time_block or csz["time"] * 4
            # read members in groups that match the ensemble chunking
            ge = max(1, csz["ensemble"])
            groups = {}
            for m in members:
                groups.setdefault(m // ge, []).append(m)
            for g, mlist in groups.items():
                names = [str(ds.ensemble.values[m]) for m in mlist]
                outs = [out_root / per / var / f"{n}.nc" for n in names]
                if all(o.exists() for o in outs):
                    continue
                sub = to_standard_units(da.isel(ensemble=mlist))
                nt = sub.sizes["time"]
                parts = []
                for t0 in range(0, nt, tblock):
                    blk = sub.isel(time=slice(t0, min(nt, t0 + tblock)),
                                   lat=xr.DataArray(ilat, dims="point"),
                                   lon=xr.DataArray(ilon, dims="point"))
                    parts.append(blk.load())
                res = xr.concat(parts, dim="time").astype("float32")
                for k, (n, o) in enumerate(zip(names, outs)):
                    if o.exists():
                        continue
                    one = res.isel(ensemble=k, drop=True).assign_coords(
                        point=("point", pts.point_id.to_numpy()),
                        UACE20=("point", pts.UACE20.to_numpy()))
                    dso = one.to_dataset(name=var)
                    dso.attrs.update({"source": stores[per], "ensemble_member": n,
                                      "variable_units": str(sub.attrs.get("units", ""))})
                    o.parent.mkdir(parents=True, exist_ok=True)
                    tmp = o.with_suffix(".tmp.nc")
                    dso.to_netcdf(tmp, encoding={var: {"zlib": True, "complevel": 4}})
                    tmp.replace(o)
                    chk = check_netcdf(o, var, len(pts), nt)
                    log.info("%s %s %s %s", per, var, n, chk)
                    if not chk["shape_ok"] or chk["nan_fraction"] > 0.001:
                        log.warning("check failed for %s", o)
    log.info("done")


if __name__ == "__main__":
    run_with_network_retry(main, log)
