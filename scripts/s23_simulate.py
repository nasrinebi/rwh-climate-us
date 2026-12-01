"""Stage 3, step 23. Daily tank simulations, 1981-2100, for every LOCA2 member.

Each future file (model.scenario.member) is joined to the historical file of
the same model and member, so every series is one continuous realisation.
At every sampling point the rainfall series drives the 30 designs of its
urban area (designs.py) at every storage depth; annual totals are summed over
the points of the urban area (each point carries the same representative
buildings, so the sums are pooled point-equivalent totals).

Demand: indoor (toilet) demand is constant per day. Irrigation is the daily
requirement of designs.py's soil bucket, driven by the member's own rainfall
and by the 1981-2010 gridMET ET0 climatology of the point, scaled for
warming steps by the Hargreaves temperature factor; the growing season also
lengthens with the warming step (Tmean + dT >= threshold).

Large-storm days: rainfall at or above the 95th percentile of the member's
own 1981-2010 wet days (>= 1 mm) at the point.

Missing values (LOCA2 store chunks without data) are skipped: storage is
carried across the gap and nothing is added to any total. The number of
missing point-days per urban area and year is stored for screening.

    python scripts\\s23_simulate.py                       all members found
    python scripts\\s23_simulate.py --models ACCESS-CM2    one model
    python scripts\\s23_simulate.py --ua 75664 --limit 1   quick test

Output: results\\sim\\loca2\\<model>.<scenario>.<member>.nc  (resumes; finished files are skipped)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

import designs as dz
from common import CODE_DIR, get_logger, load_config, paths

import sys
sys.path.insert(0, str(CODE_DIR))
from rasp import model  # noqa: E402

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s23_simulate", cfg)
P = paths(cfg)
TRANSIENT = -999.0  # warm_c marker for designs with model-specific daily warming
VARS3 = {"yield_m3": 0, "spill_m3": 2, "spill_big_m3": 5}
VARS2 = {"demand_m3": 1, "inflow_m3": 3, "inflow_big_m3": 4}


def pairs(models=None):
    fut = sorted((P["loca2"] / "future" / "pr").glob("*.nc"))
    out = []
    for f in fut:
        if f.name.endswith(".tmp.nc"):
            continue
        m, exp, mem = f.stem.split(".")[:3]
        if models and m not in models:
            continue
        h = P["loca2"] / "historical" / "pr" / f"{m}.historical.{mem}.nc"
        if not h.exists():
            log.warning("%s: no historical file for member %s; skipped", f.name, mem)
            continue
        out.append((f.stem, h, f))
    return out


def load_series(h: Path, f: Path, y0: int, y1: int):
    a = xr.open_dataset(h, use_cftime=None)["pr"]
    b = xr.open_dataset(f, use_cftime=None)["pr"]
    # keep only the dimension coordinates: some files carry extra scalar or
    # per-point coordinates (e.g. source_id) that differ between files
    a = a.reset_coords(drop=True)
    b = b.reset_coords(drop=True).sel(point=a.point.values)
    da = xr.concat([a, b], dim="time", coords="minimal", compat="override")
    idx = da.indexes["time"]
    yr, doy = dz.time_info(idx)
    keep = (yr >= y0) & (yr <= y1)
    da = da.isel(time=np.where(keep)[0])
    rain = np.asarray(da.transpose("time", "point").values, dtype=np.float32)
    pts = da.point.values.astype(str)
    a.close(), b.close()
    return rain, yr[keep], doy[keep], pts


def simulate_member(name, h, f, inputs, ua_filter, out: Path, names=None, dT_of=None):
    """names: design labels to simulate (default: all of design_names). dT_of:
    optional callable (ua, year, doy) -> daily warming (C) used for designs
    whose warm_c is TRANSIENT (step 28)."""
    t0 = time.time()
    y0, y1 = S3["periods"]["baseline"][0], S3["periods"]["last_year"]
    b0, b1 = S3["periods"]["baseline"]
    rain, yr, doy, pts = load_series(h, f, y0, y1)
    years = np.arange(y0, y1 + 1)
    if set(np.unique(yr)) != set(years):
        log.warning("%s: years present %d-%d, expected %d-%d", name, yr.min(), yr.max(), y0, y1)
    yidx = (yr - y0).astype(np.int64)
    ny = years.size
    base = (yr >= b0) & (yr <= b1)
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    nd = depths.size
    names = list(names) if names is not None else dz.design_names(S3)
    nD = len(names)
    sp = inputs["points"]
    uas = [u for u in sp.UACE20.unique() if not ua_filter or u in ua_filter]
    nU = len(uas)
    A3 = {v: np.full((nU, nD, nd, ny), np.nan, np.float32) for v in VARS3}
    A2 = {v: np.full((nU, nD, ny), np.nan, np.float32) for v in VARS2}
    miss = np.zeros((nU, ny), np.float32)
    npts = np.zeros(nU, np.int32)
    big_pt, pid_pt = [], []
    col = {p: j for j, p in enumerate(pts)}
    dm = S3["demand"]
    rule = model.RULES[S3["tank"]["rule"]]
    for iu, ua in enumerate(uas):
        des = inputs["designs"].get(ua)
        if des is None or des.empty:
            continue
        des = des[des.design.isin(names)].reset_index(drop=True)
        if des.empty:
            continue
        pos = np.array([names.index(n) for n in des.design])
        acc3 = {v: np.zeros((len(des), nd, ny)) for v in VARS3}
        acc2 = {v: np.zeros((len(des), ny)) for v in VARS2}
        for pid in sp.loc[sp.UACE20 == ua, "point_id"]:
            if pid not in col:
                continue
            r = np.ascontiguousarray(rain[:, col[pid]], dtype=np.float64)
            wet = r[base & np.isfinite(r) & (r >= 1.0)]
            big = float(np.percentile(wet, S3["events"]["large_storm_percentile"])) if wet.size > 30 else np.inf
            et0c, tmc = inputs["clim"].get(pid, inputs["clim"].get(f"UA:{ua}"))
            prm = inputs["pr_mean"].get(pid, inputs["pr_mean"].get(f"UA:{ua}"))
            for w, sub in des.groupby("warm_c"):
                tm = tmc[doy - 1]
                if w == TRANSIENT:
                    w = dT_of(ua, yr, doy)
                et0 = et0c[doy - 1] * dz.hargreaves_factor(tm, w)
                season = (tm + w) >= dm["growing_season_tmean_c"]
                irr = model.soil_irrigation_mm(r, et0, season, dm["landscape_kc"],
                                               dm["soil_capacity_mm"], dm["irrigation_efficiency"])
                arr = dz.expand(sub, depths, S3, prm)
                res = model.annual_batch(r, yidx, ny, big, irr, arr["roof_area"], arr["coef"],
                                         arr["loss_mm"], arr["capacity"], arr["indoor_m3"],
                                         arr["irr_area"], S3["tank"]["reserve_frac"], 0.5, rule, 365)
                res = res.reshape(len(sub), nd, ny, 7)
                ii = des.index.get_indexer(sub.index)
                for v, c in VARS3.items():
                    acc3[v][ii] += res[..., c]
                for v, c in VARS2.items():
                    acc2[v][ii] += res[:, 0, :, c]
                m6 = res[0, 0, :, 6]
            miss[iu] += m6
            npts[iu] += 1
            big_pt.append(big)
            pid_pt.append(pid)
        for v in VARS3:
            A3[v][iu, pos] = acc3[v]
        for v in VARS2:
            A2[v][iu, pos] = acc2[v]
    meta = pd.DataFrame([dict(design=n, cls=n[:2], rep=int(n[2]), case=n.split("_", 1)[1])
                         for n in names])
    if not npts.any():
        log.warning("%s: no urban area simulated", name)
    ds = xr.Dataset(
        {**{v: (("ua", "design", "depth_mm", "year"), A3[v]) for v in VARS3},
         **{v: (("ua", "design", "year"), A2[v]) for v in VARS2},
         "missing_point_days": (("ua", "year"), miss),
         "n_points": (("ua",), npts),
         "big_mm": (("point",), np.asarray(big_pt, np.float32))},
        coords={"ua": np.asarray(uas, str), "design": names, "depth_mm": depths, "year": years,
                "point": np.asarray(pid_pt, str), "cls": ("design", meta.cls.to_numpy()),
                "rep": ("design", meta.rep.to_numpy()), "case": ("design", meta.case.to_numpy())})
    m, exp, mem = name.split(".")[:3]
    ds.attrs.update(member=name, model=m, scenario=exp, realisation=mem,
                    rule=S3["tank"]["rule"], runoff_coef=S3["tank"]["runoff_coef"],
                    reserve_frac=S3["tank"]["reserve_frac"],
                    note="annual totals summed over the sampling points of each urban area")
    enc = {v: {"zlib": True, "complevel": 3} for v in ds.data_vars}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=enc)
    tmp.replace(out)
    log.info("%s: %d urban areas, %d points, %.0f s; missing point-days %.5f of total",
             name, nU, int(npts.sum()), time.time() - t0,
             float(miss.sum() / max(npts.sum() * len(yr), 1)))


def load_inputs():
    sp = pd.read_parquet(P["processed"] / "study_points.parquet")
    roof = pd.read_parquet(P["processed"] / "roof_classes.parquet")
    occ = pd.read_parquet(P["processed"] / "ua_occupancy.parquet").set_index("UACE20")
    clim = dz.climatology_by_point(pd.read_parquet(P["processed"] / "ua_et0_climatology.parquet"))
    pb = pd.read_parquet(P["processed"] / "point_baseline_gridmet.parquet")
    pr_mean = dict(zip(pb.point_id, pb.pr_mean_mm_d))
    pr_mean.update({f"UA:{u}": v for u, v in pb.groupby("UACE20").pr_mean_mm_d.mean().items()})
    des = {}
    for ua in sp.UACE20.unique():
        if ua not in occ.index:
            log.warning("%s: no occupancy row; residential designs skipped", ua)
        o = occ.loc[ua] if ua in occ.index else pd.Series(dtype=float)
        des[ua] = dz.build_designs(ua, roof[roof.UACE20 == ua], o, S3).reset_index(drop=True)
    return dict(points=sp, designs=des, clim=clim, pr_mean=pr_mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--ua", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="process at most N members")
    a = ap.parse_args()
    inputs = load_inputs()
    nd = {u: len(d) for u, d in inputs["designs"].items()}
    log.info("designs per urban area: %s", pd.Series(nd).value_counts().to_dict())
    roof = pd.read_parquet(P["processed"] / "roof_classes.parquet")
    occ = pd.read_parquet(P["processed"] / "ua_occupancy.parquet")
    sp = inputs["points"]
    for u, n in nd.items():
        if n < 30:
            r = roof[roof.UACE20 == u]
            log.warning("urban area %s: %d designs; %d sampling points; roof classes %s; "
                        "occupancy row %s; buildings by class %s", u, n, int((sp.UACE20 == u).sum()),
                        sorted(r.cls), u in set(occ.UACE20), dict(zip(r.cls, r.n)))
    todo = pairs(a.models)
    log.info("member series found: %d", len(todo))
    done = 0
    for name, h, f in todo:
        out = P["results"] / "sim" / "loca2" / f"{name}.nc"
        if out.exists():
            continue
        simulate_member(name, h, f, inputs, set(a.ua) if a.ua else None, out)
        done += 1
        if a.limit and done >= a.limit:
            break
    log.info("done")


if __name__ == "__main__":
    main()
