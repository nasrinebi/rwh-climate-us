"""Stage 3, step 26. Hourly versus daily simulation with CONUS404 (current
climate) and CONUS404-PGW (pseudo-global-warming) rainfall.

At every CONUS404 point the same designs as in s23 are simulated twice for
each climate: with the hourly series and with daily totals of the same series
(local standard time days). Years with at least 90% of hours present in both
runs are used; a day with any missing hour in either run is treated as
missing in all four runs (storage carried, nothing counted). Demand has the same daily totals in both: indoor
demand is spread over hour-ending 9-18 (08:00-18:00 local), as in RASP, and
the daily irrigation requirement is applied in hour-ending 6. ET0 and the
growing season are the gridMET 1981-2010 climatology in both climates, so the
PGW-minus-current differences isolate the rainfall change. Large-storm days
are local days with rainfall at or above the 95th percentile of current-climate
wet days (>= 1 mm) at the point; in the hourly runs every hour of such a day
is flagged.

    python scripts\\s26_subdaily.py

Outputs (results\\subdaily):
  point_totals.parquet   totals over all complete years common to both runs
  summary.csv            reliabilities, daily-minus-hourly differences and the
                         PGW-minus-current change at each step length
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xarray as xr
import yaml

import designs as dz
from common import CODE_DIR, get_logger, load_config, paths

sys.path.insert(0, str(CODE_DIR))
from rasp import model  # noqa: E402

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s26_subdaily", cfg)
P = paths(cfg)
VAR = cfg["conus404"]["precip_variable"]
COLS = ["yield", "demand", "spill", "inflow", "inflow_big", "spill_big"]
IDX = [0, 1, 2, 3, 4, 5]


def read_hourly(which):
    files = sorted(f for f in (P["conus404"] / which).glob(f"{VAR}_*.nc")
                   if not f.name.endswith(".tmp.nc"))
    if not files:
        raise FileNotFoundError(f"no CONUS404 files in {P['conus404'] / which}")
    parts = []
    for f in files:
        with xr.open_dataset(f) as d:
            parts.append(d[VAR].transpose("time", "point").load())
    common = set(parts[0].point.values.astype(str))
    for p in parts[1:]:
        common &= set(p.point.values.astype(str))
    pts = sorted(common)
    da = xr.concat([p.sel(point=pts) for p in parts], dim="time").sortby("time")
    return da


def local_frame(da, lon):
    """(hours, points) array in local standard time, trimmed to complete local years."""
    off = np.round(np.asarray(lon) / 15.0).astype(int)  # hours, negative in the US
    t = pd.DatetimeIndex(da.time.values)
    out = {}
    for j, pid in enumerate(da.point.values.astype(str)):
        s = pd.Series(da.values[:, j].astype(float), index=t + pd.Timedelta(hours=int(off[j])))
        out[pid] = s
    return out


def usable_years(s: pd.Series, min_frac: float = 0.9):
    n = s.groupby(s.index.year).count()
    need = np.array([8784 if pd.Timestamp(int(y), 1, 1).is_leap_year else 8760 for y in n.index])
    return set(n.index[n.to_numpy() >= min_frac * need])


def on_full_grid(s: pd.Series, years) -> pd.Series:
    """Hourly series on a complete local-time grid for the given years (365-day
    years, 29 February removed); missing hours are NaN."""
    years = sorted(years)
    idx = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    idx = idx[idx.year.isin(years) & ~((idx.month == 2) & (idx.day == 29))]
    return s[~s.index.duplicated()].reindex(idx)


def run_point(rh, rd, years_d, years_h, doy_d, big, des, et0c, tmc, prm, depths):
    """Daily and hourly runs at one point; returns {(step): array (K, 6) totals}."""
    dm, tk = S3["demand"], S3["tank"]
    rule = model.RULES[tk["rule"]]
    y0 = years_d.min()
    ny = int(years_d.max() - y0 + 1)
    yd = (years_d - y0).astype(np.int64)
    yh = (years_h - y0).astype(np.int64)
    flag_d = np.nan_to_num(rd) >= big
    flag_h = np.repeat(flag_d, 24)
    prof_d = np.ones(rd.size)
    hour = np.tile(np.arange(1, 25), rd.size)
    prof_h = np.where((hour >= 9) & (hour <= 18), 24.0 / 10.0, 0.0)
    out = {"daily": np.zeros((len(des), len(depths), 6)), "hourly": np.zeros((len(des), len(depths), 6))}
    for w, sub in des.groupby("warm_c"):
        tm = tmc[doy_d - 1]
        et0 = et0c[doy_d - 1] * dz.hargreaves_factor(tm, w)
        season = (tm + w) >= dm["growing_season_tmean_c"]
        irr_d = model.soil_irrigation_mm(rd, et0, season, dm["landscape_kc"],
                                         dm["soil_capacity_mm"], dm["irrigation_efficiency"])
        irr_h = np.zeros(rh.size)
        irr_h[5::24] = irr_d
        arr = dz.expand(sub, depths, S3, prm)
        ii = des.index.get_indexer(sub.index)
        rd_ = model.annual_batch_flag(rd, flag_d, yd, ny, irr_d, prof_d, arr["roof_area"], arr["coef"],
                                      arr["loss_mm"], arr["capacity"], arr["indoor_m3"], arr["irr_area"],
                                      tk["reserve_frac"], 0.5, rule, 365)
        rh_ = model.annual_batch_flag(rh, flag_h, yh, ny, irr_h, prof_h, arr["roof_area"], arr["coef"],
                                      arr["loss_mm"], arr["capacity"], arr["indoor_m3"] / 24.0,
                                      arr["irr_area"], tk["reserve_frac"], 0.5, rule, 365 * 24)
        out["daily"][ii] = rd_.sum(axis=1)[:, IDX].reshape(len(sub), len(depths), 6)
        out["hourly"][ii] = rh_.sum(axis=1)[:, IDX].reshape(len(sub), len(depths), 6)
    return out, ny


def main():
    sys.path.insert(0, str(CODE_DIR / "scripts"))
    from s23_simulate import load_inputs
    inp = load_inputs()
    sp = inp["points"].set_index("point_id")
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    hist, pgw = read_hourly("historical"), read_hourly("pgw")
    pts = [p for p in hist.point.values.astype(str) if p in set(pgw.point.values.astype(str))]
    log.info("CONUS404 points in both runs: %d", len(pts))
    lon = sp.loc[pts, "lon"].to_numpy()
    H = local_frame(hist.sel(point=pts), lon)
    G = local_frame(pgw.sel(point=pts), lon)
    rows = []
    for k, pid in enumerate(pts, 1):
        ua = sp.loc[pid, "UACE20"]
        des = inp["designs"].get(ua)
        if des is None or des.empty:
            continue
        yrs = sorted(usable_years(H[pid]) & usable_years(G[pid]))
        if len(yrs) < 10:
            log.warning("%s: only %d usable years; skipped", pid, len(yrs))
            continue
        et0c, tmc = inp["clim"].get(pid, inp["clim"].get(f"UA:{ua}"))
        prm = inp["pr_mean"].get(pid, inp["pr_mean"].get(f"UA:{ua}"))
        # one missing-data mask for both climates and both step lengths: a day
        # with any missing hour in either run is missing everywhere
        sH, sG = on_full_grid(H[pid], yrs), on_full_grid(G[pid], yrs)
        day = sH.index.normalize()
        bad = (sH.isna() | sG.isna()).groupby(day).transform("any").to_numpy()
        n_bad_days = int(bad.sum() / 24)
        big = None
        for clim, s in (("current", sH), ("pgw", sG)):
            rh = np.where(bad, np.nan, s.to_numpy())
            rd = pd.Series(rh, index=s.index).groupby(day).sum(min_count=24).to_numpy()
            days = pd.DatetimeIndex(day.unique())
            yd, doy = dz.time_info(days)
            yh = s.index.year.to_numpy()
            if big is None:
                wet = rd[np.isfinite(rd) & (rd >= 1.0)]
                big = float(np.percentile(wet, S3["events"]["large_storm_percentile"]))
            res, ny = run_point(rh, rd, yd, yh, doy, big, des, et0c, tmc, prm, depths)
            for step, a in res.items():
                df = pd.DataFrame(a.reshape(-1, 6), columns=COLS)
                df.insert(0, "depth_mm", np.tile(depths, len(des)))
                df.insert(0, "design", np.repeat(des.design.to_numpy(), len(depths)))
                df["point_id"], df["UACE20"], df["climate"], df["step"] = pid, ua, clim, step
                df["n_years"], df["big_mm"], df["max_hourly_mm"] = len(yrs), big, float(np.nanmax(rh))
                df["missing_days"] = n_bad_days
                rows.append(df)
        if k % 10 == 0 or k == len(pts):
            log.info("[%d/%d] points done", k, len(pts))
    t = pd.concat(rows, ignore_index=True)
    out = P["results"] / "subdaily"
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "point_totals.parquet", index=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        t["WS"] = t["yield"] / t.demand
        t["RC"] = 1 - t.spill / t.inflow
        t["ER"] = 1 - t.spill_big / t.inflow_big
    w = t.pivot_table(index=["point_id", "UACE20", "design", "depth_mm"], columns=["climate", "step"],
                      values=["WS", "RC", "ER"])
    w.columns = [f"{a}_{b}_{c}" for a, b, c in w.columns]
    for ind in ("WS", "RC", "ER"):
        for c in ("current", "pgw"):
            w[f"{ind}_{c}_daily_minus_hourly"] = w[f"{ind}_{c}_daily"] - w[f"{ind}_{c}_hourly"]
        for s_ in ("daily", "hourly"):
            w[f"{ind}_change_{s_}"] = w[f"{ind}_pgw_{s_}"] - w[f"{ind}_current_{s_}"]
        w[f"{ind}_change_error_daily"] = w[f"{ind}_change_daily"] - w[f"{ind}_change_hourly"]
    w.reset_index().to_csv(out / "summary.csv", index=False)
    r = w.reset_index()
    for dep in (5, 20, 60):
        x = r[(r.depth_mm == dep) & (r.design == "SF2_indoor")]
        if len(x):
            log.info("SF2_indoor %d mm: daily-minus-hourly RC (current) median %.3f; "
                     "PGW change RC hourly %.3f, daily %.3f (medians over %d points)", dep,
                     x.RC_current_daily_minus_hourly.median(), x.RC_change_hourly.median(),
                     x.RC_change_daily.median(), len(x))
    log.info("done")


if __name__ == "__main__":
    main()
