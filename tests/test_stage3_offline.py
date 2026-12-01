"""Offline end-to-end test of Stage 3 (steps 20-26) on mock inputs written in
the formats produced by Stage 2 (column names, dimension names, file names).
One mock urban area dries in the future, the other is stationary.

    python -m pytest -q tests/test_stage3_offline.py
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
from shapely.geometry import box

CODE = Path(__file__).resolve().parents[1]
UAS = {"75664": (37.50, -77.45), "63217": (36.90, -76.30)}  # drying, stationary


def _zip_shp(gdf, folder: Path, stem: str):
    d = folder / stem
    d.mkdir(parents=True, exist_ok=True)
    gdf.to_file(d / f"{stem}.shp")
    with zipfile.ZipFile(folder / f"{stem}.zip", "w") as z:
        for f in d.iterdir():
            z.write(f, f.name)


def _rain(rng, n, wet_p, scale=9.0):
    return np.where(rng.random(n) < wet_p, rng.gamma(0.75, scale, n), 0.0)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("RWH_US")
    raw, pro = r / "data" / "raw", r / "data" / "processed"
    for d in (pro, raw / "census", raw / "acs", raw / "svi", raw / "usa_structures" / "by_ua",
              raw / "gridmet", raw / "loca2" / "historical" / "pr", raw / "loca2" / "future" / "pr",
              raw / "conus404" / "historical", raw / "conus404" / "pgw", raw / "usgs_wateruse"):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    pts, tracts, tua, acs, svi, ua_geo = [], [], [], [], [], []
    for u, (la, lo) in UAS.items():
        ua_geo.append({"UACE20": u, "NAME20": f"Mock {u}", "population": 900000, "region": "South",
                       "geometry": box(lo - 0.15, la - 0.15, lo + 0.15, la + 0.15)})
        for k in range(3):
            pts.append({"UACE20": u, "point_id": f"{u}_{k:02d}", "lat": la + 0.0625 * (k - 1),
                        "lon": lo + 0.0625 * (k - 1), "selection": "inside"})
        for k in range(4):
            gid = f"51{u[:3]}{k:06d}"
            x0, y0 = lo - 0.14 + 0.07 * k, la - 0.1
            tracts.append({"GEOID": gid, "STATEFP": "51", "geometry": box(x0, y0, x0 + 0.07, y0 + 0.2)})
            tua.append({"GEOID": gid, "STATEFP": "51", "UACE20": u, "NAME20": f"Mock {u}", "pop_total": 5000})
            sf, mf = 1200 - 200 * k, 300 + 150 * k
            acs.append({"GEOID": gid, "pop_total": 5000, "households": 2000, "avg_household_size": 2.3 + 0.2 * k,
                        "units_total": 2200, "units_1_detached": sf, "units_1_attached": 50, "units_mobile": 20,
                        "units_2": 40, "units_3_4": 60, "units_5_9": 80, "units_10_19": 100,
                        "units_20_49": mf, "units_50_plus": 2200 - sf - 50 - 20 - 40 - 60 - 80 - 100 - mf,
                        "units_boat_rv": 0})
            svi.append({"FIPS": gid, "ST_ABBR": "VA", "E_TOTPOP": 5000, "RPL_THEMES": 0.1 + 0.25 * k})
        # buildings: residential, multifamily, commercial, agricultural
        n = 4000
        kind = rng.choice(["SF", "MH", "MF", "COM", "IND", "AG", "LODGE", "RUNK"], n,
                          p=[.64, .04, .1, .12, .05, .03, .01, .01])
        occ = np.select([np.isin(kind, ["SF", "MH", "MF", "LODGE", "RUNK"]), kind == "COM", kind == "IND"],
                        ["Residential", "Commercial", "Industrial"], "Agriculture")
        prim = np.select([kind == "SF", kind == "MH", kind == "MF", kind == "LODGE", kind == "RUNK"],
                         ["Single Family Dwelling", "Manufactured Home", "Multi - Family Dwelling",
                          "Temporary Lodging", "Unclassified"], "")
        area = np.where(kind == "MF", rng.lognormal(6.3, .5, n),
                        np.where(np.isin(kind, ["COM", "IND"]), rng.lognormal(7.0, .7, n),
                                 rng.lognormal(5.1, .35, n)))
        tk = rng.integers(0, 4, n)
        area = area * (1 + 0.1 * (3 - tk))  # larger roofs in less vulnerable tracts
        lon = lo - 0.14 + 0.07 * tk + rng.uniform(0.005, 0.065, n)
        lat = la - 0.1 + rng.uniform(0.01, 0.19, n)
        code = np.array([f"51{u[:3]}{t:06d}{b:04d}" for t, b in zip(tk, rng.integers(1000, 4000, n))])
        if u == "63217":
            code[:] = "N/A"  # forces point-in-polygon tract assignment
        pd.DataFrame({"OBJECTID": np.arange(n), "OCC_CLS": occ, "PRIM_OCC": prim, "SQMETERS": area,
                      "CENSUSCODE": code, "LATITUDE": lat, "LONGITUDE": lon}
                     ).to_parquet(raw / "usa_structures" / "by_ua" / f"{u}.parquet")
    pts = pd.DataFrame(pts)
    pts.to_parquet(pro / "study_points.parquet", index=False)
    gpd.GeoDataFrame(ua_geo, crs="EPSG:4326").to_parquet(pro / "urban_areas.parquet")
    pd.DataFrame(tua).to_parquet(pro / "tract_urban_area.parquet", index=False)
    _zip_shp(gpd.GeoDataFrame(tracts, crs="EPSG:4326"), raw / "census", "cb_2022_us_tract_500k")
    pd.DataFrame(acs).to_parquet(raw / "acs" / "acs5_2022_tract.parquet", index=False)
    pd.DataFrame(svi).to_parquet(raw / "svi" / "svi2022_us_tract.parquet", index=False)
    pd.DataFrame({"GEOID": ["5167000", None], "NAME": ["Mock City", None], "STATEFP": ["51", None],
                  "n_outfalls": [12, 1], "n_permits": [1, 1], "UACE20": ["75664", "75664"]}
                 ).to_parquet(pro / "cso_by_place.parquet", index=False)

    # gridMET daily 1979-2025 at every point; dims (time, point)
    t = pd.date_range("1979-01-01", "2025-12-31", freq="D")
    doy = t.dayofyear.to_numpy()
    seas = np.sin(2 * np.pi * (doy - 105) / 365)
    pid = pts.point_id.to_numpy()
    P = len(pid)
    tm = 14 + 11 * seas[:, None] + rng.normal(0, 3, (t.size, P))
    g = {"pet": np.clip(3.2 + 2.6 * seas[:, None] + rng.normal(0, .6, (t.size, P)), 0, None),
         "tmmx": tm + 6 + 273.15, "tmmn": tm - 6 + 273.15,
         "pr": np.column_stack([_rain(rng, t.size, 0.3) for _ in range(P)])}
    for k, v in g.items():
        xr.DataArray(v.astype("float32"), dims=("time", "point"),
                     coords={"time": t, "point": pid}, name=k).to_dataset().to_netcdf(
            raw / "gridmet" / f"gridmet_{k}_1979_2025.nc")

    # LOCA2 point files: historical 1981-2014 and future 2015-2100
    th = pd.date_range("1981-01-01", "2014-12-31", freq="D")
    tf = pd.date_range("2015-01-01", "2100-12-31", freq="D")
    members = [("ACCESS-CM2", "ssp245", "r1i1p1f1"), ("ACCESS-CM2", "ssp585", "r1i1p1f1"),
               ("MIROC6", "ssp245", "r1i1p1f1")] + [("CESM2-LENS", "ssp370", f"r{k}i1p1f1") for k in range(1, 5)]
    drying = np.array([u == "75664" for u in pts.UACE20])
    for m, exp, mem in members:
        for per, tt in (("historical", th), ("future", tf)):
            yrs = tt.year.to_numpy()
            f = np.clip((yrs - 2030) / 70, 0, None)[:, None] * drying[None, :]
            wet_p = 0.30 * (1 - 0.45 * f)
            pr = np.where(rng.random((tt.size, P)) < wet_p, rng.gamma(0.75, 9.0, (tt.size, P)), 0.0)
            if m == "MIROC6" and per == "future":
                pr[1000:1468, 1] = np.nan  # one missing store chunk at one point
            if m == "ACCESS-CM2":
                pr[(tt.month == 2) & (tt.day == 29)] = np.nan  # 365-day model on a standard axis
            name = f"{m}.{'historical' if per == 'historical' else exp}.{mem}"
            out = raw / "loca2" / per / "pr" / f"{name}.nc"
            if out.exists():
                continue
            ds = xr.DataArray(pr.astype("float32"), dims=("time", "point"),
                              coords={"time": tt, "point": pid, "UACE20": ("point", pts.UACE20.to_numpy())},
                              name="pr").to_dataset()
            ds.attrs["ensemble_member"] = name
            if mem == "r2i1p1f1" and per == "future":
                ds = ds.assign_coords(source_id="CESM2-LENS")  # extra coordinate in one file
            ds.to_netcdf(out)

    # CONUS404 hourly (UTC), first point of each urban area, 1990-2001
    cp = pts.groupby("UACE20").head(1)
    for which, mult in (("historical", 1.0), ("pgw", 1.25)):
        for yr in range(1990, 2002):
            th_ = pd.date_range(f"{yr}-01-01", f"{yr}-12-31 23:00", freq="h")
            n = th_.size
            pr = np.where(rng.random((n, len(cp))) < 0.03, rng.gamma(0.5, 3.0 * mult, (n, len(cp))), 0.0)
            if yr == 1995:
                pr[1000:1144, 0] = np.nan  # one 144-hour store chunk missing
            xr.DataArray(pr.astype("float32"), dims=("time", "point"),
                         coords={"time": th_, "point": cp.point_id.to_numpy(),
                                 "UACE20": ("point", cp.UACE20.to_numpy())},
                         name="PREC_ACC_NC").to_dataset().to_netcdf(
                raw / "conus404" / which / f"PREC_ACC_NC_{yr}.nc")
    return r


def _run(root, *args):
    env = dict(os.environ, RWH_ROOT=str(root))
    res = subprocess.run([sys.executable, *args], cwd=CODE / "scripts", env=env,
                         capture_output=True, text=True)
    print(res.stdout[-4000:], res.stderr[-4000:])
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def test_stage3(root):
    out = _run(root, "s20_gap_inventory.py")
    g = pd.read_csv(root / "results/qc/climate_gaps.csv")
    assert (g.steps == 468).any()
    assert (g.steps == 1).any()  # 29 February in the 365-day model

    out = _run(root, "s21_building_stock.py")
    assert "used point in polygon" in out
    rc = pd.read_parquet(root / "data/processed/roof_classes.parquet")
    assert set(rc.cls) == {"SF", "MF", "NR", "XX"}
    assert (rc.rep1_m2 < rc.rep2_m2).all() and (rc.rep2_m2 < rc.rep3_m2).all()
    tb = pd.read_parquet(root / "data/processed/tract_buildings.parquet")
    assert tb.GEOID.notna().mean() > 0.99
    assert tb.n.sum() == 8000
    nb = pd.read_parquet(next((root / "data/raw/usa_structures/by_ua").glob("*.parquet")))
    import importlib.util
    spec = importlib.util.spec_from_file_location("s21", CODE / "scripts" / "s21_building_stock.py")
    cls = dict(zip(["Temporary Lodging", "Unclassified", "Manufactured Home", "Multi - Family Dwelling"],
                   ["NR", "XX", "SF", "MF"]))
    sys.path.insert(0, str(CODE / "scripts"))
    os.environ["RWH_ROOT"] = str(root)
    m21 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m21)
    got = m21.classify(pd.Series(["Residential"] * 4), pd.Series(list(cls)))
    assert list(got) == list(cls.values())

    _run(root, "s22_demand_inputs.py")
    occ = pd.read_parquet(root / "data/processed/ua_occupancy.parquet")
    assert occ.persons_per_SF.between(1, 5).all() and occ.persons_per_m2_MF.gt(0).all()
    cl = pd.read_parquet(root / "data/processed/ua_et0_climatology.parquet")
    assert len(cl) == 6 * 365 and cl.season.any() and not cl.season.all()
    hv = pd.read_csv(root / "results/qc/hargreaves_vs_pm.csv")
    assert len(hv) == 6

    out = _run(root, "s23_simulate.py")
    files = sorted((root / "results/sim/loca2").glob("*.nc"))
    assert len(files) == 7
    with xr.open_dataset(root / "results/sim/loca2/ACCESS-CM2.ssp245.r1i1p1f1.nc") as d:
        assert d.sizes["year"] == 120 and d.sizes["depth_mm"] == 16 and d.sizes["design"] == 30
        assert int(d.n_points.sum()) == 6
        # 29 February is missing in every leap year at every point
        assert float(d.missing_point_days.sel(year=2000).sum()) == 6
        y, dm = d.yield_m3.values, d.demand_m3.values[:, :, None, :]
        assert np.nanmax(y - dm) <= 1e-6          # yield never exceeds demand
        assert (np.diff(d.yield_m3.sum("year").values, axis=2) >= -1e-6).all()  # monotone in depth
        assert (np.diff(d.spill_m3.sum("year").values, axis=2) <= 1e-6).all()
    with xr.open_dataset(root / "results/sim/loca2/MIROC6.ssp245.r1i1p1f1.nc") as d:
        assert float(d.missing_point_days.sum()) == 468

    _run(root, "s24_emergence.py")
    s = pd.read_parquet(root / "results/emergence/ensemble_summary.parquet")
    m = pd.read_parquet(root / "results/emergence/member_metrics.parquet")
    assert set(m.indicator) == {"WS", "RC", "ER"}
    ws = m[(m.indicator == "WS") & (m.design == "SF2_indoor") & (m.d0_flag == 0)]
    dry, wet = ws[ws.UACE20 == "75664"], ws[ws.UACE20 == "63217"]
    assert dry.ratio_late.median() > 1.2 and abs(wet.ratio_late.median() - 1) < 0.25
    assert dry.toe.notna().mean() >= 0.8 and wet.toe.notna().mean() <= 0.5
    assert dry.lapse_persistent.notna().all()
    assert dry.lapse_sig.notna().mean() >= 0.8 and wet.lapse_sig.notna().mean() <= 0.4
    assert set(s.scenario) == {"ssp245", "ssp370", "ssp585"}
    assert (s[s.scenario == "ssp370"].n_models == 1).all()  # one member per model in the summary
    lc = pd.read_parquet(root / "results/emergence/lens_noise_check.parquet")
    assert lc.n_members.eq(4).all()
    assert lc.ratio_residual_to_lens.median() == pytest.approx(1.0, abs=0.6)

    _run(root, "s25_equity_cso.py")
    q = pd.read_csv(root / "results/equity/svi_quartile_summary.csv")
    assert set(q.svi_q) == {1, 2, 3, 4}
    c = pd.read_csv(root / "results/cso/cso_ua_summary.csv")
    assert set(c.UACE20.astype(str)) == {"75664"}
    assert c.ER_median.between(0, 1).all()

    out = _run(root, "s27_followup.py")
    cb = pd.read_parquet(root / "results/followup/cobenefit_members.parquet")
    assert cb.RC_base.between(0, 1).all() and cb.ER_base.dropna().between(0, 1).all()
    wm = pd.read_parquet(root / "results/followup/warming_members.parquet")
    assert (wm.ratio_warming_only.dropna() >= 0.999).mean() > 0.95  # more ET0, more storage
    assert np.allclose(wm.loc[wm.warming_c == 0, "ratio_warming_only"].dropna(), 1) if (wm.warming_c == 0).any() else True
    rs = pd.read_csv(root / "results/followup/summary_rain_signal_ua.csv", dtype={"UACE20": str})
    dry = rs[(rs.UACE20 == "75664")].wet_day_frac.median()
    wet = rs[(rs.UACE20 == "63217")].wet_day_frac.median()
    assert dry < -0.2 and abs(wet) < 0.05

    # step 28: monthly model temperature (CMIP6 format) for all but one main member;
    # LOCA2 daily tasmax/tasmin for MIROC6 to test the fallback
    pts = pd.read_parquet(root / "data/processed/study_points.parquet")
    uas = sorted(pts.UACE20.unique())
    cdir = root / "data/raw/cmip6_tas"
    cdir.mkdir(parents=True, exist_ok=True)
    for f in sorted((root / "data/raw/loca2/future/pr").glob("*.nc")):
        m, exp, mem = f.stem.split(".")[:3]
        for e, (y0, y1) in (("historical", (1981, 2014)), (exp, (2015, 2100))):
            yrs = np.repeat(np.arange(y0, y1 + 1), 12)
            mon = np.tile(np.arange(1, 13), y1 - y0 + 1)
            tas = 12 + 10 * np.sin((mon - 4) / 12 * 2 * np.pi) + 0.04 * np.clip(yrs - 2000, 0, None)
            if m == "MIROC6":
                d = pd.date_range(f"{y0}-01-01", f"{y1}-12-31", freq="D")
                tm = (12 + 10 * np.sin((d.month.to_numpy() - 4) / 12 * 2 * np.pi)
                      + 0.04 * np.clip(d.year.to_numpy() - 2000, 0, None))
                per = "historical" if e == "historical" else "future"
                for v, off in (("tasmax", 6), ("tasmin", -6)):
                    (root / f"data/raw/loca2/{per}/{v}").mkdir(parents=True, exist_ok=True)
                    xr.DataArray(np.repeat((tm + off)[:, None], len(pts), 1).astype("float32"),
                                 dims=("time", "point"), coords={"time": d, "point": pts.point_id.to_numpy()},
                                 name=v).to_dataset().to_netcdf(root / f"data/raw/loca2/{per}/{v}/{m}.{e}.{mem}.nc")
                continue
            xr.Dataset({"tas": (("time", "ua"), np.repeat(tas[:, None], len(uas), 1).astype("float32"))},
                       coords={"year": ("time", yrs), "month": ("time", mon), "ua": uas}
                       ).to_netcdf(cdir / f"{m}.{e}.{mem}.nc")
    out = _run(root, "s28_transient_warming.py")
    assert "LOCA2 daily tasmax/tasmin" in out
    tm = pd.read_parquet(root / "results/emergence_transient/member_metrics.parquet")
    p28 = tm.assign(case=tm.design.str.split("_", n=1).str[1]).groupby("case").ratio_late.median()
    assert p28["irr1_wT"] > p28["irr1_w0"] * 1.05
    wt = pd.read_csv(root / "results/emergence_transient/warming_by_ua.csv")
    late = wt[wt.period == "2071-2100"].dT_annual_c
    assert np.allclose(late, 0.04 * (2085.5 - 2000) - 0.04 * (1995.5 + 0.5 * 0 - 2000) * 0 - 0.04 * np.mean(np.clip(np.arange(1981, 2011) - 2000, 0, None)), atol=0.05)

    out = _run(root, "s29_sensitivity.py")
    sv = pd.read_csv(root / "results/sensitivity/summary.csv")
    assert {"ref_wT", "a05_wT", "et15_wT", "fixs_wT", "et15fixs_wT"} <= set(sv.variant)
    m29 = pd.read_parquet(root / "results/sensitivity/member_metrics.parquet")
    m28 = tm[tm.design == "SF2_irr1_wT"].set_index(["member", "UACE20"]).d0_mm
    r29 = m29[m29.design == "SF2_ref_wT"].set_index(["member", "UACE20"]).d0_mm
    np.testing.assert_allclose(r29.reindex(m28.index), m28, rtol=1e-6)   # reproduces step 28
    med = m29.groupby("design").ratio_late.median()
    assert med["SF2_et15fixs_wT"] <= med["SF2_ref_wT"] + 1e-9            # less demand growth, less storage

    out = _run(root, "s31_exposure.py")
    ex = pd.read_csv(root / "results/exposure/exposure_summary.csv")
    assert set(ex.window_end) == {2050, 2070, 2100}
    assert (ex.sf_buildings >= 0).all() and (ex.share_sf_buildings <= 1).all()

    out = _run(root, "s25_equity_cso.py")
    assert "model warming" in out
    q = pd.read_csv(root / "results/equity/svi_quartile_summary.csv")
    assert "irr1_wT" in set(q.case)

    out = _run(root, "s26_subdaily.py")
    sd = pd.read_csv(root / "results/subdaily/summary.csv")
    x = sd[(sd.design == "SF2_indoor")]
    # hourly and daily give the same inflow, so RC differs only through the step length
    t = pd.read_parquet(root / "results/subdaily/point_totals.parquet")
    a = t.pivot_table(index=["point_id", "design", "depth_mm", "climate"], columns="step", values="inflow")
    np.testing.assert_allclose(a.daily, a.hourly, rtol=1e-9)
    d = t.pivot_table(index=["point_id", "design", "depth_mm", "climate"], columns="step", values="demand")
    np.testing.assert_allclose(d.daily, d.hourly, rtol=1e-9)
    assert x.RC_change_hourly.notna().all()
    assert (t.groupby("point_id").missing_days.first() >= 6).sum() == 1

    # step 32: data archive with redacted logs
    (root / "logs" / "s02_download_census.log").write_text(
        "GET https://api.census.gov/data?get=NAME&key=abc123def&for=tract:*\n"
        "C:\\Users\\someone\\miniforge3\\lib\\site.py\ncontact someone@example.org\n", encoding="utf-8")
    out = _run(root, "s32_export_data.py", "--version", "test")
    arc = root / "archive" / "RWH_US_data_test"
    names = {f.name for f in arc.iterdir()}
    assert {"README_data.md", "DATA_DICTIONARY.csv", "FILE_LIST.csv", "CHECKSUMS_sha256.txt"} <= names
    assert {"03_emergence_stepped_warming.zip", "07_exposure_buildings.zip", "13_logs.zip"} <= names
    import zipfile
    with zipfile.ZipFile(arc / "13_logs.zip") as z:
        txt = z.read("logs/s02_download_census.log").decode()
    assert "abc123def" not in txt and "someone" not in txt and "key=REDACTED" in txt
    dd = pd.read_csv(arc / "DATA_DICTIONARY.csv")
    assert dd.description.notna().any()
