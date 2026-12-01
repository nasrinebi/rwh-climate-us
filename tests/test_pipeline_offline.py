"""Offline integration test of steps 6-9 on small mock datasets that copy the
structure of the real sources (dimension names, coordinate conventions, LOCA2
grid spacing, CONUS404 curvilinear coordinates). No network access is used.

    python -m pytest -q tests/test_pipeline_offline.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Point, box

CODE = Path(__file__).resolve().parents[1]


def _zip_shp(gdf, folder: Path, stem: str):
    d = folder / stem
    d.mkdir(parents=True, exist_ok=True)
    gdf.to_file(d / f"{stem}.shp")
    with zipfile.ZipFile(folder / f"{stem}.zip", "w") as z:
        for f in d.iterdir():
            z.write(f, f.name)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("RWH_US")
    raw = r / "data" / "raw"
    # two urban areas near Richmond VA (one coastal box crossing water in LOCA2)
    ua = gpd.GeoDataFrame({"UACE20": ["75664", "63217"], "NAME20": ["Richmond, VA", "Norfolk, VA"]},
                          geometry=[box(-77.6, 37.4, -77.3, 37.7), box(-76.40, 36.80, -76.15, 37.00)],
                          crs="EPSG:4326")
    _zip_shp(ua, raw / "census", "tl_2023_us_uac20")
    tracts, acs = [], []
    k = 0
    for x0, y0 in [(-77.55, 37.45), (-77.40, 37.60), (-76.35, 36.85), (-76.20, 36.95), (-78.5, 38.5)]:
        for dx in (0.0, 0.03):
            gid = f"51{760 + k:03d}{100000 + k:06d}"
            tracts.append({"GEOID": gid, "STATEFP": "51", "geometry": box(x0 + dx, y0, x0 + dx + 0.02, y0 + 0.02)})
            acs.append({"GEOID": gid, "pop_total": 40000})
            k += 1
    _zip_shp(gpd.GeoDataFrame(tracts, crs="EPSG:4326"), raw / "census", "cb_2022_us_tract_500k")
    pl = gpd.GeoDataFrame({"GEOID": ["5167000", "5157000"], "NAME": ["Richmond", "Norfolk"],
                           "STATEFP": ["51", "51"]},
                          geometry=[box(-77.6, 37.4, -77.3, 37.7), box(-76.4, 36.8, -76.15, 37.0)],
                          crs="EPSG:4326")
    _zip_shp(pl, raw / "census", "cb_2022_us_place_500k")
    (raw / "acs").mkdir(parents=True)
    pd.DataFrame(acs).to_parquet(raw / "acs" / "acs5_2022_tract.parquet")
    (raw / "epa_cso").mkdir(parents=True)
    pd.DataFrame({"NPDES_ID": ["VA0063177", "VA0063177", "VA0025151"],
                  "PF_LAT": [37.52, 37.55, 36.9], "PF_LON": [-77.45, -77.42, -76.3]}
                 ).to_parquet(raw / "epa_cso" / "cso_outfalls.parquet")

    # mock LOCA2 stores: exact 1/16 degree grid, 0-360 longitudes, ensemble dim
    lat = 23.90625 + 0.0625 * np.arange(200, 230)
    lon = 234.53125 + 0.0625 * np.arange(755, 800)
    rng = np.random.default_rng(0)
    for per, ens, t0, nt in [("historical", ["ACCESS-CM2.historical.r1i1p1f1", "ACCESS-CM2.historical.r2i1p1f1",
                                             "MIROC6.historical.r1i1p1f1"], "1950-01-01", 400),
                             ("future", ["ACCESS-CM2.ssp245.r1i1p1f1", "ACCESS-CM2.ssp245.r2i1p1f1",
                                         "MIROC6.ssp245.r1i1p1f1", "MIROC6.ssp585.r1i1p1f1"], "2015-01-01", 300)]:
        shape = (len(ens), nt, lat.size, lon.size)
        pr = rng.gamma(0.4, 5.0, shape).astype("float32")
        pr[:, :, :, -12:] = np.nan  # "ocean" columns east of about -76.2
        ds = xr.Dataset({"pr": (("ensemble", "time", "lat", "lon"), pr, {"units": "mm d-1"}),
                         "tasmax": (("ensemble", "time", "lat", "lon"), rng.normal(20, 8, shape).astype("float32"), {"units": "degC"}),
                         "tasmin": (("ensemble", "time", "lat", "lon"), rng.normal(8, 8, shape).astype("float32"), {"units": "degC"})},
                        coords={"ensemble": ens, "time": pd.date_range(t0, periods=nt, freq="D"),
                                "lat": lat, "lon": lon})
        enc = {v: {"chunks": (1, 128, 16, 16)} for v in ("pr", "tasmax", "tasmin")}
        ds.to_zarr(r / f"loca2_{per}.zarr", encoding=enc, consolidated=True)

    # mock CONUS404: curvilinear 2-D lat/lon, dims (time, y, x)
    y, x = np.arange(60), np.arange(80)
    Y, X = np.meshgrid(y, x, indexing="ij")
    lat2 = 36.0 + 0.036 * Y + 0.002 * X
    lon2 = -78.5 + 0.045 * X - 0.002 * Y
    for which in ("hist", "pgw"):
        nt = 24 * 365 * 2
        p = np.where(rng.random((nt, 60, 80)) < 0.05, rng.gamma(0.6, 3.0, (nt, 60, 80)), 0).astype("float32")
        ds = xr.Dataset({"PREC_ACC_NC": (("time", "y", "x"), p, {"units": "mm"})},
                        coords={"time": pd.date_range("1990-01-01", periods=nt, freq="h"),
                                "lat": (("y", "x"), lat2), "lon": (("y", "x"), lon2)})
        ds.to_zarr(r / f"c404_{which}.zarr", encoding={"PREC_ACC_NC": {"chunks": (720, 30, 40)}},
                   consolidated=True)
    return r


def _run(root, *args):
    env = dict(os.environ, RWH_ROOT=str(root))
    res = subprocess.run([sys.executable, *args], cwd=CODE / "scripts", env=env,
                         capture_output=True, text=True)
    print(res.stdout[-3000:], res.stderr[-3000:])
    assert res.returncode == 0, res.stderr[-2000:]
    return res.stdout


def test_steps_6_to_8(root):
    _run(root, "s00_make_folders.py")
    out = _run(root, "s06_build_study_units.py")
    assert "study urban areas: 2" in out
    pts = pd.read_parquet(root / "data/processed/study_points.parquet")
    assert set(pts.UACE20) == {"75664", "63217"}
    assert pts.groupby("UACE20").size().max() <= 9
    # every point lies on a LOCA2 cell centre
    assert np.allclose(((pts.lat - 23.90625) / 0.0625) % 1, 0, atol=1e-6)
    cso = pd.read_parquet(root / "data/processed/cso_by_place.parquet")
    assert cso.set_index("NAME").loc["Richmond", "n_outfalls"] == 2

    _run(root, "s07_extract_loca2.py", "--dry-run", "--hist-start-year", "1950",
         "--store-historical", str(root / "loca2_historical.zarr"),
         "--store-future", str(root / "loca2_future.zarr"))
    _run(root, "s07_extract_loca2.py",
         "--store-historical", str(root / "loca2_historical.zarr"),
         "--store-future", str(root / "loca2_future.zarr"),
         "--scenarios", "ssp245", "--members", "first", "--hist-start-year", "1950")
    idx = pd.read_csv(root / "data/raw/loca2/loca2_point_index.csv")
    hist = sorted((root / "data/raw/loca2/historical/pr").glob("*.nc"))
    fut = sorted((root / "data/raw/loca2/future/pr").glob("*.nc"))
    assert len(hist) == 2 and len(fut) == 2  # first member per model; ssp585 excluded
    src = xr.open_zarr(root / "loca2_historical.zarr")
    with xr.open_dataset(hist[1]) as d:
        assert d.pr.sizes == {"time": 400, "point": len(pts)}
        assert float(d.pr.isnull().mean()) == 0.0  # water cells were avoided
        # values equal the source cell exactly
        r0 = idx.iloc[0]
        ref = src.pr.sel(ensemble=d.attrs["ensemble_member"]).isel(lat=int(r0.ilat), lon=int(r0.ilon)).values
        np.testing.assert_array_equal(d.pr.isel(point=0).values, ref)

    _run(root, "s08_extract_conus404.py", "--points-per-ua", "1",
         "--store-historical", str(root / "c404_hist.zarr"),
         "--store-pgw", str(root / "c404_pgw.zarr"))
    c = sorted((root / "data/raw/conus404/pgw").glob("*.nc"))
    assert [f.stem for f in c] == ["PREC_ACC_NC_1990", "PREC_ACC_NC_1991"]
    cidx = pd.read_csv(root / "data/raw/conus404/conus404_point_index.csv")
    assert cidx.dist_km.max() < 3.5
    src = xr.open_zarr(root / "c404_pgw.zarr")
    with xr.open_dataset(c[0]) as d:
        ref = src.PREC_ACC_NC.sel(time="1990").isel(y=int(cidx.iy[0]), x=int(cidx.ix[0])).values
        np.testing.assert_allclose(d.PREC_ACC_NC.isel(point=0).values, ref)
