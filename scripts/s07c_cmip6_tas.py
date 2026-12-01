"""Step 7c. Monthly near-surface air temperature (tas) of the CMIP6 runs that
LOCA2 downscaled, from the public CMIP6 archive on Google Cloud (Pangeo).

For every LOCA2 precipitation member used in the main ensemble (lowest
realisation per model and scenario), the same CMIP6 run (source_id,
experiment_id, member_id) is looked up in the archive catalog. Monthly tas is
read at the model grid cell nearest each study point and averaged over the
points of each urban area. Step 28 converts it to warming relative to the
run's own 1981-2010 climate.

LOCA2 names the CESM2 large ensemble "CESM2-LENS"; it is looked up as
source_id CESM2 with the same member_id, and reported if absent.

    python scripts\\s07c_cmip6_tas.py --check      availability only (reads the catalog)
    python scripts\\s07c_cmip6_tas.py              download what is available

Outputs:
  logs\\s07c_availability.csv                  one row per run needed
  data\\raw\\cmip6_tas\\<model>.<experiment>.<member>.nc   tas (degC), dims (time, ua), monthly
Interrupted runs resume: finished files are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import xarray as xr

from common import get_logger, load_config, paths

try:  # newer common.py restarts the run after network drops
    from common import run_with_network_retry
except ImportError:  # older common.py: run once
    def run_with_network_retry(main, log):
        return main()

cfg = load_config()
log = get_logger("s07c_cmip6_tas", cfg)
P = paths(cfg)
OUT = P["raw"] / "cmip6_tas"
CATALOGS = ["https://storage.googleapis.com/cmip6/pangeo-cmip6.csv",
            "https://storage.googleapis.com/cmip6/cmip6-zarr-consolidated-stores.csv"]
SOURCE_ALIAS = {"CESM2-LENS": "CESM2"}
Y0, Y1 = 1981, 2100


def needed_runs() -> pd.DataFrame:
    """LOCA2 main-ensemble runs present on disk, with the historical run of the same member."""
    rows = []
    for f in sorted((P["loca2"] / "future" / "pr").glob("*.nc")):
        if f.name.endswith(".tmp.nc"):
            continue
        m, exp, mem = f.stem.split(".")[:3]
        rows.append((m, exp, mem))
    df = pd.DataFrame(rows, columns=["model", "experiment", "member"])
    r = df.member.str.extract(r"r(\d+)", expand=False).astype(int)
    df = df[r == r.groupby([df.model, df.experiment]).transform("min")]
    hist = df[["model", "member"]].drop_duplicates().assign(experiment="historical")
    return pd.concat([hist, df], ignore_index=True)[["model", "experiment", "member"]]


def load_catalog() -> pd.DataFrame:
    cache = OUT / "catalog_Amon_tas.csv"
    if cache.exists():
        return pd.read_csv(cache)
    last = None
    for url in CATALOGS:
        try:
            log.info("reading catalog %s (large file, a few minutes)", url)
            parts = []
            for ch in pd.read_csv(url, chunksize=500_000, dtype=str):
                parts.append(ch[(ch.table_id == "Amon") & (ch.variable_id == "tas")])
            cat = pd.concat(parts, ignore_index=True)
            OUT.mkdir(parents=True, exist_ok=True)
            cat.to_csv(cache, index=False)
            log.info("catalog: %d Amon tas stores", len(cat))
            return cat
        except Exception as e:  # try the next catalog
            last = e
            log.warning("catalog %s not readable: %s", url, e)
    raise RuntimeError(f"no CMIP6 catalog could be read: {last}")


def match(need: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in need.iterrows():
        src = SOURCE_ALIAS.get(r.model, r.model)
        c = cat[(cat.source_id == src) & (cat.experiment_id == r.experiment)]
        exact = c[c.member_id == r.member]
        if len(exact):
            pick = exact.sort_values(["grid_label", "version"] if "version" in exact else ["grid_label"])
            gn = pick[pick.grid_label == "gn"]
            pick = (gn if len(gn) else pick).iloc[-1]
            out.append({**r.to_dict(), "source_id": src, "found": True,
                        "grid_label": pick.grid_label, "zstore": pick.zstore,
                        "members_available": ""})
        else:
            out.append({**r.to_dict(), "source_id": src, "found": False, "grid_label": "",
                        "zstore": "", "members_available": " ".join(sorted(c.member_id.unique())[:12])})
    return pd.DataFrame(out)


def https(zstore: str) -> str:
    return zstore.replace("gs://", "https://storage.googleapis.com/")


def nearest_index(lat_grid, lon_grid, lat, lon):
    """Nearest cell for 1-D (regular or Gaussian) or 2-D model grids; lon in 0-360."""
    lon = np.mod(lon, 360.0)
    if lat_grid.ndim == 1:
        iy = np.abs(lat_grid[:, None] - lat[None, :]).argmin(axis=0)
        dl = np.abs(((np.mod(lon_grid, 360.0)[:, None] - lon[None, :]) + 180) % 360 - 180)
        ix = dl.argmin(axis=0)
        return iy, ix
    from scipy.spatial import cKDTree
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    t = cKDTree(xyz(lat_grid.ravel(), np.mod(lon_grid.ravel(), 360)))
    _, k = t.query(xyz(lat, lon))
    return np.unravel_index(k, lat_grid.shape)


def extract(row, pts: pd.DataFrame, out: Path):
    ds = xr.open_zarr(fsspec.get_mapper(https(row.zstore)), consolidated=True, use_cftime=True)
    tas = ds["tas"]
    latn = next(n for n in ("lat", "latitude", "nav_lat") if n in ds.variables)
    lonn = next(n for n in ("lon", "longitude", "nav_lon") if n in ds.variables)
    la, lo = ds[latn].values, ds[lonn].values
    years = np.array([t.year for t in tas.indexes["time"]])
    y0, y1 = (Y0, 2014) if row.experiment == "historical" else (2015, Y1)
    keep = np.where((years >= y0) & (years <= y1))[0]
    if keep.size == 0:
        raise ValueError(f"no months in {y0}-{y1}")
    tas = tas.isel(time=keep)
    ydim, xdim = [d for d in tas.dims if d != "time"][-2:]
    iy, ix = nearest_index(la, lo, pts.lat.to_numpy(), pts.lon.to_numpy())
    cells = pd.DataFrame({"iy": iy, "ix": ix, "UACE20": pts.UACE20.to_numpy()})
    uniq = cells[["iy", "ix"]].drop_duplicates().reset_index(drop=True)
    y_lo, y_hi, x_lo, x_hi = uniq.iy.min(), uniq.iy.max(), uniq.ix.min(), uniq.ix.max()
    box = tas.isel({ydim: slice(y_lo, y_hi + 1), xdim: slice(x_lo, x_hi + 1)}).load()
    vals = box.values[:, cells.iy - y_lo, cells.ix - x_lo]          # (time, points)
    if float(np.nanmean(vals)) > 100:                                 # K to degC
        vals = vals - 273.15
    df = pd.DataFrame(vals, columns=cells.UACE20)
    ua = df.T.groupby(level=0).mean().T                               # mean over points of each UA
    t = tas.indexes["time"]
    da = xr.DataArray(ua.to_numpy().astype("float32"), dims=("time", "ua"),
                      coords={"year": ("time", np.array([x.year for x in t])),
                              "month": ("time", np.array([x.month for x in t])),
                              "ua": np.asarray(ua.columns, dtype=str)}, name="tas")
    o = da.to_dataset()
    o.attrs.update(source_id=row.source_id, loca2_model=row.model, experiment_id=row.experiment,
                   member_id=row.member, zstore=row.zstore, units="degC",
                   note="monthly tas at the model cell nearest each study point, mean over the "
                        "points of each urban area")
    tmp = out.with_suffix(".tmp.nc")
    o.to_netcdf(tmp)
    tmp.replace(out)
    return int(keep.size), len(uniq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="availability only")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    need = needed_runs()
    cat = load_catalog()
    av = match(need, cat)
    av.to_csv(P["logs"] / "s07c_availability.csv", index=False)
    log.info("runs needed: %d; found in the archive: %d", len(av), int(av.found.sum()))
    for _, r in av[~av.found].iterrows():
        log.warning("not in the archive: %s %s %s (source_id %s); members there: %s",
                    r.model, r.experiment, r.member, r.source_id, r.members_available or "none")
    if a.check:
        return
    pts = pd.read_parquet(P["processed"] / "study_points.parquet")
    for k, r in enumerate(av[av.found].itertuples(), 1):
        out = OUT / f"{r.model}.{r.experiment}.{r.member}.nc"
        if out.exists():
            continue
        try:
            n, c = extract(r, pts, out)
        except (KeyError, ValueError, IndexError, StopIteration) as e:
            log.error("%s: not extracted (%s: %s)", out.name, type(e).__name__, e)
            continue
        log.info("[%d/%d] %s: %d months, %d model cells", k, int(av.found.sum()), out.name, n, c)
    log.info("done")


if __name__ == "__main__":
    run_with_network_retry(main, log)
