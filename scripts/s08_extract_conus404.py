"""Step 8. Extract hourly precipitation from CONUS404 (historical, water years
1980-2021) and CONUS404 PGW (the same weather under pseudo-global warming) at
the study points, for the comparison of hourly and daily simulation.

Sources (HyTEST catalog, USGS Open Storage Network, anonymous S3):
  s3://hytest/conus404/conus404_hourly.zarr          doi:10.5066/P9PHPK4F
  s3://hytest/conus404-pgw/conus404-pgw_hourly.zarr  doi:10.5066/P9HH85UU
Variable PREC_ACC_NC (accumulated precipitation over the hourly output
interval, mm), 4 km Lambert conformal grid with 2-D lat/lon coordinates.

The full hourly stores are very large; the dry run reports how much must be
read for the selected points. Use --points-per-ua 1 (urban-area centre cell
only) and --ua to limit the extraction if the transfer is too large.

    python scripts\\s08_extract_conus404.py --dry-run
    python scripts\\s08_extract_conus404.py --points-per-ua 1
    python scripts\\s08_extract_conus404.py --points-per-ua 1 --years 1981 2010
    python scripts\\s08_extract_conus404.py --points-per-ua 1 --years 1981 2010 --tiles 2_5 3_6

Cost: chunks are 144 h x 175 x 175 cells, so the transfer is set by the number
of spatial tiles (about 700 km x 700 km each), not by the number of points.
The dry run lists the tiles that contain study urban areas with their
population and region, so a climatically diverse subset can be chosen.

Outputs: data\\raw\\conus404\\<historical|pgw>\\PREC_ACC_NC_<year>.nc
         data\\raw\\conus404\\conus404_point_index.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import xarray as xr

from common import get_logger, load_config, paths, run_with_network_retry
from extract_points import chunk_transfer_estimate, nearest_curvilinear, open_store

cfg = load_config()
log = get_logger("s08_extract_conus404", cfg)
P = paths(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="*", default=["historical", "pgw"])
    ap.add_argument("--points-per-ua", type=int, default=0,
                    help="0 = all study points; 1 = first point of each urban area")
    ap.add_argument("--ua", nargs="*", default=[], help="UACE20 codes to keep")
    ap.add_argument("--tiles", nargs="*", default=[],
                    help="spatial chunk tiles to keep, e.g. 2_5 3_6 (listed by --dry-run)")
    ap.add_argument("--years", nargs=2, type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--store-historical", default=cfg["conus404"]["store_historical"])
    ap.add_argument("--store-pgw", default=cfg["conus404"]["store_pgw"])
    a = ap.parse_args()
    var = cfg["conus404"]["precip_variable"]

    pts = pd.read_parquet(P["processed"] / "study_points.parquet")
    if a.ua:
        pts = pts[pts.UACE20.isin(a.ua)]
    if a.points_per_ua:
        pts = pts.groupby("UACE20").head(a.points_per_ua)
    pts = pts.reset_index(drop=True)
    stores = {"historical": a.store_historical, "pgw": a.store_pgw}

    for which in a.which:
        ds = open_store(stores[which], cfg["osn_endpoint"])
        da = ds[var]
        log.info("%s: %s dims %s units %s", which, var, dict(da.sizes),
                 da.attrs.get("units"))
        lat2d = ds["lat"].values
        lon2d = ds["lon"].values
        iy, ix, dkm = nearest_curvilinear(lat2d, lon2d, pts.lat.to_numpy(),
                                          pts.lon.to_numpy())
        ydim, xdim = [d for d in da.dims if d != "time"]
        csz = dict(zip(da.dims, da.encoding.get("chunks") or [max(c) for c in da.chunks]))
        tile = [f"{a_}_{b_}" for a_, b_ in zip(iy // csz[ydim], ix // csz[xdim])]
        idx = pd.DataFrame({"point_id": pts.point_id, "UACE20": pts.UACE20, "tile": tile,
                            "iy": iy, "ix": ix, "dist_km": dkm,
                            "cell_lat": lat2d[iy, ix], "cell_lon": lon2d[iy, ix]})
        uaf = P["processed"] / "urban_areas.parquet"
        if uaf.exists():
            ua = pd.read_parquet(uaf, columns=["UACE20", "NAME20", "population", "region"])
            t = idx.drop_duplicates("UACE20").merge(ua, on="UACE20", how="left")
            rep = (t.groupby("tile").agg(urban_areas=("UACE20", "size"),
                                         population_M=("population", lambda x: x.sum() / 1e6),
                                         regions=("region", lambda x: ",".join(sorted(set(x.dropna())))),
                                         examples=("NAME20", lambda x: "; ".join(list(x)[:3])))
                   .sort_values("population_M", ascending=False))
            log.info("%s tiles containing study points:\n%s", which, rep.to_string())
            rep.to_csv(P["logs"] / f"s08_tiles_{which}.csv")
        if a.tiles:
            keep = idx.tile.isin(a.tiles).to_numpy()
            idx, pts = idx[keep].reset_index(drop=True), pts[keep].reset_index(drop=True)
            iy, ix = iy[keep], ix[keep]
            log.info("%s: %d points kept in tiles %s", which, len(pts), a.tiles)
        log.info("%s: nearest-cell distance max %.2f km", which, dkm.max())
        est = chunk_transfer_estimate(da, {ydim: iy, xdim: ix})
        log.info("%s: %d points; %s", which, len(pts), json.dumps(est))
        if a.dry_run:
            continue
        out_dir = P["conus404"] / which
        out_dir.mkdir(parents=True, exist_ok=True)
        idx.to_csv(P["conus404"] / "conus404_point_index.csv", index=False)
        years = np.unique(da.time.dt.year.values)
        if a.years:
            years = years[(years >= a.years[0]) & (years <= a.years[1])]
        for yr in years:
            out = out_dir / f"{var}_{yr}.nc"
            if out.exists():
                continue
            sub = da.sel(time=str(yr)).isel({ydim: xr.DataArray(iy, dims="point"),
                                            xdim: xr.DataArray(ix, dims="point")})
            res = sub.load().astype("float32")
            drop = [c for c in res.coords if c not in ("time",)]
            res = res.drop_vars(drop).assign_coords(
                point=("point", pts.point_id.to_numpy()),
                UACE20=("point", pts.UACE20.to_numpy()))
            dso = res.to_dataset(name=var)
            dso.attrs.update({"source": stores[which], "units": str(da.attrs.get("units"))})
            tmp = out.with_suffix(".tmp.nc")
            dso.to_netcdf(tmp, encoding={var: {"zlib": True, "complevel": 4}})
            tmp.replace(out)
            v = dso[var]
            log.info("%s %d: %d h x %d points, NaN %.4f, max %.1f mm/h, mean annual %.0f mm",
                     which, yr, v.sizes["time"], v.sizes["point"],
                     float(v.isnull().mean()), float(v.max()),
                     float(v.sum("time").mean()))
    log.info("done")


if __name__ == "__main__":
    run_with_network_retry(main, log)
