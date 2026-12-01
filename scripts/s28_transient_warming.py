"""Stage 4, step 28. Irrigation designs with the warming of each climate model run.

For every main-ensemble LOCA2 member (lowest realisation per model and
scenario), the monthly near-surface air temperature of the same CMIP6 run
(step 7c) gives the warming of each urban area relative to that run's own
1981-2010 monthly climate:
    dT(year, month) = T(year, month) - mean T(1981-2010, month)
Each day takes the dT of its month. ET0 is the gridMET 1981-2010 climatology
scaled by the Hargreaves temperature factor (Tclim + dT + 17.8)/(Tclim + 17.8),
and the growing season is Tclim + dT >= the threshold, as for the fixed steps in
step 23. Where the CMIP6 run is not in the cloud archive, monthly means of the
daily LOCA2 tasmax and tasmin of the same member are used, if downloaded.

The single-family and multifamily irrigation designs (irrigated area = roof)
are simulated twice with the member's own rainfall: with the 1981-2010 demand
climate (irr1_w0, as in step 23) and with the run's warming (irr1_wT). The
step 24 metrics (design depth, lapse years, time of emergence, storage ratios)
are then computed for both.

    python scripts\\s28_transient_warming.py

Outputs:
  results\\sim\\loca2_transient\\<member>.nc
  results\\emergence_transient\\member_metrics.parquet, ensemble_summary.parquet
  results\\emergence_transient\\warming_by_ua.csv   dT of 2036-2065 and 2071-2100 per member
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from common import CODE_DIR, get_logger, load_config, paths

sys.path.insert(0, str(CODE_DIR / "scripts"))
import s23_simulate as s23  # noqa: E402
import s24_emergence as s24  # noqa: E402

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s28_transient_warming", cfg)
P = paths(cfg)
SIM = P["results"] / "sim" / "loca2_transient"
OUT = P["results"] / "emergence_transient"
MONTH_OF_DOY = pd.date_range("2001-01-01", periods=365, freq="D").month.to_numpy()  # doy 1..365
B0, B1 = S3["periods"]["baseline"]


def design_names():
    return [f"{c}{k}_irr1_{w}" for c in ("SF", "MF") for k in (1, 2, 3) for w in ("w0", "wT")]


def transient_designs(designs: dict) -> dict:
    out = {}
    for ua, d in designs.items():
        if d is None or d.empty:
            out[ua] = d
            continue
        base = d[d.cls.isin(["SF", "MF"]) & (d.case == "irr1_w0")]
        tr = base.assign(design=base.design.str.replace("_w0", "_wT", regex=False),
                         case="irr1_wT", warm_c=s23.TRANSIENT)
        out[ua] = pd.concat([base, tr], ignore_index=True)
    return out


def monthly_from_cmip6(model, member, scen):
    d = P["raw"] / "cmip6_tas"
    fh, ff = d / f"{model}.historical.{member}.nc", d / f"{model}.{scen}.{member}.nc"
    if not (fh.exists() and ff.exists()):
        return None
    parts = []
    for f in (fh, ff):
        with xr.open_dataset(f) as ds:
            df = pd.DataFrame(ds.tas.values, columns=ds.ua.values.astype(str))
            df["year"], df["month"] = ds.year.values, ds.month.values
            parts.append(df)
    return pd.concat(parts, ignore_index=True), "CMIP6 monthly tas (cloud archive)"


def monthly_from_loca2(model, member, scen, sp):
    files = {}
    for per, exp in (("historical", "historical"), ("future", scen)):
        for v in ("tasmax", "tasmin"):
            f = P["loca2"] / per / v / f"{model}.{exp}.{member}.nc"
            if not f.exists():
                return None
            files[(per, v)] = f
    parts = []
    for per in ("historical", "future"):
        with xr.open_dataset(files[(per, "tasmax")]) as a, xr.open_dataset(files[(per, "tasmin")]) as b:
            tx = a["tasmax"].transpose("time", "point")
            tn = b["tasmin"].transpose("time", "point").sel(point=tx.point.values)
            tm = (tx.values.astype(float) + tn.values.astype(float)) / 2
            if np.nanmean(tm) > 100:
                tm = tm - 273.15
            idx = tx.indexes["time"]
            yr = np.array([t.year for t in idx]) if not isinstance(idx, pd.DatetimeIndex) else idx.year.to_numpy()
            mo = np.array([t.month for t in idx]) if not isinstance(idx, pd.DatetimeIndex) else idx.month.to_numpy()
            pts = tx.point.values.astype(str)
        ua_of = sp.set_index("point_id").UACE20.reindex(pts).to_numpy()
        df = pd.DataFrame(tm, columns=pts)
        df["year"], df["month"] = yr, mo
        m = df.groupby(["year", "month"]).mean()                      # monthly mean per point
        u = m.T.groupby(ua_of).mean().T.reset_index()                  # mean over points of each UA
        parts.append(u)
    return pd.concat(parts, ignore_index=True), "LOCA2 daily tasmax/tasmin, monthly means"


def warming_table(mon: pd.DataFrame) -> pd.DataFrame:
    """dT(year, month) per urban area relative to the run's 1981-2010 monthly means."""
    mon = mon.groupby(["year", "month"]).mean()
    base = mon[(mon.index.get_level_values(0) >= B0) & (mon.index.get_level_values(0) <= B1)]
    clim = base.groupby(level=1).mean()
    dT = mon - clim.reindex(mon.index.get_level_values(1)).to_numpy()
    # months with no temperature (missing LOCA2 store chunks): interpolate the
    # same calendar month linearly between the neighbouring years
    n_missing = int(dT.isna().to_numpy().sum())
    if n_missing:
        dT = dT.groupby(level=1, group_keys=False).apply(
            lambda g: g.interpolate(method="linear", limit_direction="both"))
        dT = dT.sort_index()
        log.info("filled %d missing urban-area months by interpolation between years", n_missing)
    return dT


def make_dT_of(dT: pd.DataFrame):
    cache = {}

    def dT_of(ua, yr, doy):
        key = (ua, len(yr))
        if key not in cache:
            mo = MONTH_OF_DOY[np.clip(doy, 1, 365) - 1]
            idx = pd.MultiIndex.from_arrays([yr, mo])
            if ua in dT.columns:
                v = dT[ua].reindex(idx).to_numpy(float)
            else:
                v = np.full(len(yr), np.nan)
            cache[key] = np.nan_to_num(v, nan=0.0)  # months without temperature: no warming
            if np.isnan(v).any():
                log.warning("urban area %s: %d days without model temperature (dT = 0)", ua, int(np.isnan(v).sum()))
        return cache[key]
    return dT_of


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    inputs = s23.load_inputs()
    inputs["designs"] = transient_designs(inputs["designs"])
    names = design_names()
    sp = inputs["points"]
    todo = s23.pairs()
    r = pd.Series([n.split(".")[2] for n, _, _ in todo]).str.extract(r"r(\d+)", expand=False).astype(int)
    key = pd.Series([".".join(n.split(".")[:2]) for n, _, _ in todo])
    first = r == r.groupby(key).transform("min")
    todo = [t for t, k in zip(todo, first) if k]
    log.info("main-ensemble members: %d", len(todo))
    w_rows, done = [], []
    for name, h, f in todo:
        model, scen, member = name.split(".")[:3]
        src = monthly_from_cmip6(model, member, scen) or monthly_from_loca2(model, member, scen, sp)
        if src is None:
            log.warning("%s: no model temperature (CMIP6 or LOCA2); skipped", name)
            continue
        mon, label = src
        dT = warming_table(mon)
        for per, (y0, y1) in (("2036-2065", (2036, 2065)), ("2071-2100", (2071, 2100))):
            sel = dT[(dT.index.get_level_values(0) >= y0) & (dT.index.get_level_values(0) <= y1)]
            w_rows.append(pd.DataFrame({"member": name, "model": model, "scenario": scen, "period": per,
                                        "source": label, "UACE20": sel.columns,
                                        "dT_annual_c": sel.mean().to_numpy(),
                                        "dT_JJA_c": sel[sel.index.get_level_values(1).isin([6, 7, 8])].mean().to_numpy()}))
        out = SIM / f"{name}.nc"
        if not out.exists():
            s23.simulate_member(name, h, f, inputs, None, out, names=names, dT_of=make_dT_of(dT))
        done.append(out)
        log.info("%s: warming from %s", name, label)
    OUT.mkdir(parents=True, exist_ok=True)
    wt = pd.concat(w_rows, ignore_index=True)
    wt.to_csv(OUT / "warming_by_ua.csv", index=False)
    for (sc, per), g in wt.groupby(["scenario", "period"]):
        m = g.groupby("UACE20")[["dT_annual_c", "dT_JJA_c"]].median()
        log.info("%s %s warming vs 1981-2010, median over urban areas of the model median: annual %.2f C, "
                 "JJA %.2f C (5th-95th of urban areas, annual %.2f to %.2f)", sc, per,
                 m.dT_annual_c.median(), m.dT_JJA_c.median(), *m.dT_annual_c.quantile([.05, .95]))
    w = int(S3["periods"]["window_years"])
    target = float(S3["targets"]["reliability"])
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    parts = []
    for f in done:
        m, t = s24.member_metrics(f, w, target, depths)
        parts.append(m[m.indicator == "WS"])
    met = pd.concat(parts, ignore_index=True)
    met.to_parquet(OUT / "member_metrics.parquet", index=False)
    s = s24.ensemble_summary(met)
    s.to_parquet(OUT / "ensemble_summary.parquet", index=False)
    s["cls"], s["rep"], s["case"] = s.design.str[:2], s.design.str[2], s.design.str.split("_", n=1).str[1]
    for (sc, cls, case), g in s[s.rep == "2"].groupby(["scenario", "cls", "case"]):
        log.info("%s %s2 %s: %d urban areas; 0.8 not reachable at 300 mm in 2071-2100 for %.1f%% of "
                 "member-urban areas", sc, cls, case, len(g), 100 * g.frac_late_beyond_range.mean())
        log.info("%s %s2 %s: %d urban areas; storage ratio 2071-2100 median %.3f (90th pct %.3f); "
                 "share of urban areas where >= 50%% of models emerge %.2f, lapse %.2f; "
                 "median time of emergence where >= 50%% emerge: %s",
                 sc, cls, case, len(g), g.ratio_late_median.median(), g.ratio_late_median.quantile(.9),
                 float((g.frac_emerged >= .5).mean()), float((g.frac_lapsed >= .5).mean()),
                 f"{g.loc[g.frac_emerged >= .5, 'toe_median'].median():.0f}" if (g.frac_emerged >= .5).any() else "none")
    log.info("done")


if __name__ == "__main__":
    main()
