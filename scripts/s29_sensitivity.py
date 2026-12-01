"""Stage 4, step 29. Sensitivity of the irrigation result to the demand model.

The warming result of step 28 rests on three demand assumptions: reference
evapotranspiration (ET0) scaled by the temperature term of the Hargreaves
equation, a growing season that lengthens with warming, and an irrigated area
equal to the roof. This step repeats the step 28 simulation for the median
single-family and multifamily roofs (SF2, MF2) with each assumption changed:

  ref_w0, ref_wT   step 28 settings (check: should reproduce step 28)
  a05_w0, a05_wT   irrigated area = 0.5 x roof
  et15_wT          ET0 x (1 + 0.015 dT): 1.5% per degree C, the low end of the
                   Penman-Monteith response in CMIP5 (Scheff and Frierson 2014),
                   instead of the Hargreaves term (2.3-3.6% per C at 10-25 C)
  fixs_wT          growing season held at the 1981-2010 climatology
  et15fixs_wT      both of the last two (lowest demand response)

w0 = 1981-2010 demand climate, wT = warming of each model run (as step 28).
The storage ratio, emergence and lapse are computed as in step 24.

    python scripts\\s29_sensitivity.py                  all main-ensemble members
    python scripts\\s29_sensitivity.py --limit 1        quick test (one member)

Run after step 28. Outputs:
  results\\sim\\loca2_sensitivity\\<member>.nc
  results\\sensitivity\\member_metrics.parquet, ensemble_summary.parquet
  results\\sensitivity\\summary.csv     one row per scenario, class and variant
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from common import CODE_DIR, get_logger, load_config, paths

sys.path.insert(0, str(CODE_DIR / "scripts"))
sys.path.insert(0, str(CODE_DIR))
import designs as dz  # noqa: E402
import s23_simulate as s23  # noqa: E402
import s24_emergence as s24  # noqa: E402
import s28_transient_warming as s28  # noqa: E402
from rasp import model  # noqa: E402

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s29_sensitivity", cfg)
P = paths(cfg)
SIM = P["results"] / "sim" / "loca2_sensitivity"
OUT = P["results"] / "sensitivity"
ET_RATE = 0.015  # fraction of ET0 per degree C for the et15 variants

# variant: irrigated area / roof, warming on, ET0 scaling, growing season
VARIANTS = {
    "ref_w0": (1.0, False, "hargreaves", "warm"),
    "ref_wT": (1.0, True, "hargreaves", "warm"),
    "a05_w0": (0.5, False, "hargreaves", "warm"),
    "a05_wT": (0.5, True, "hargreaves", "warm"),
    "et15_wT": (1.0, True, "linear", "warm"),
    "fixs_wT": (1.0, True, "hargreaves", "fixed"),
    "et15fixs_wT": (1.0, True, "linear", "fixed"),
}
CLASSES = ("SF", "MF")


def design_names():
    return [f"{c}2_{v}" for c in CLASSES for v in VARIANTS]


def variant_designs(designs: dict) -> dict:
    """SF2 and MF2 rows of the step 23 irrigation design, one row per variant."""
    out = {}
    for ua, d in designs.items():
        if d is None or d.empty:
            continue
        base = d[d.cls.isin(CLASSES) & (d.rep == 2) & (d.case == "irr1_w0")]
        rows = []
        for v, (area, _, _, _) in VARIANTS.items():
            rows.append(base.assign(design=base.cls + "2_" + v, case=v,
                                    irr_area_m2=area * base.roof_m2))
        if rows:
            out[ua] = pd.concat(rows, ignore_index=True)
    return out


def irrigation(r, et0c, tmc, doy, dT, et_mode, season_mode, dm):
    tm = tmc[doy - 1]
    if et_mode == "hargreaves":
        f = dz.hargreaves_factor(tm, dT)
    else:
        f = np.clip(1.0 + ET_RATE * dT, 0.0, None)
    et0 = et0c[doy - 1] * f
    t_season = tm + dT if season_mode == "warm" else tm
    season = t_season >= dm["growing_season_tmean_c"]
    return model.soil_irrigation_mm(r, et0, season, dm["landscape_kc"],
                                    dm["soil_capacity_mm"], dm["irrigation_efficiency"])


def simulate(name, h, f, inputs, out, dT_of, ua_filter=None):
    t0 = time.time()
    y0, y1 = S3["periods"]["baseline"][0], S3["periods"]["last_year"]
    b0, b1 = S3["periods"]["baseline"]
    rain, yr, doy, pts = s23.load_series(h, f, y0, y1)
    years = np.arange(y0, y1 + 1)
    yidx = (yr - y0).astype(np.int64)
    ny = years.size
    base = (yr >= b0) & (yr <= b1)
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    nd = depths.size
    names = design_names()
    nD = len(names)
    sp = inputs["points"]
    uas = [u for u in sp.UACE20.unique() if not ua_filter or u in ua_filter]
    nU = len(uas)
    A3 = {v: np.full((nU, nD, nd, ny), np.nan, np.float32) for v in s23.VARS3}
    A2 = {v: np.full((nU, nD, ny), np.nan, np.float32) for v in s23.VARS2}
    miss = np.zeros((nU, ny), np.float32)
    npts = np.zeros(nU, np.int32)
    col = {p: j for j, p in enumerate(pts)}
    dm = S3["demand"]
    rule = model.RULES[S3["tank"]["rule"]]
    for iu, ua in enumerate(uas):
        des = inputs["designs"].get(ua)
        if des is None or des.empty:
            continue
        pos = np.array([names.index(n) for n in des.design])
        acc3 = {v: np.zeros((len(des), nd, ny)) for v in s23.VARS3}
        acc2 = {v: np.zeros((len(des), ny)) for v in s23.VARS2}
        dT = dT_of(ua, yr, doy)
        for pid in sp.loc[sp.UACE20 == ua, "point_id"]:
            if pid not in col:
                continue
            r = np.ascontiguousarray(rain[:, col[pid]], dtype=np.float64)
            wet = r[base & np.isfinite(r) & (r >= 1.0)]
            big = float(np.percentile(wet, S3["events"]["large_storm_percentile"])) if wet.size > 30 else np.inf
            et0c, tmc = inputs["clim"].get(pid, inputs["clim"].get(f"UA:{ua}"))
            prm = inputs["pr_mean"].get(pid, inputs["pr_mean"].get(f"UA:{ua}"))
            irr_cache = {}
            for v, (_, warm, et_mode, season_mode) in VARIANTS.items():
                key = (warm, et_mode, season_mode)
                if key not in irr_cache:
                    irr_cache[key] = irrigation(r, et0c, tmc, doy, dT if warm else 0.0,
                                                et_mode, season_mode, dm)
                sub = des[des.case == v]
                if sub.empty:
                    continue
                arr = dz.expand(sub, depths, S3, prm)
                res = model.annual_batch(r, yidx, ny, big, irr_cache[key], arr["roof_area"], arr["coef"],
                                         arr["loss_mm"], arr["capacity"], arr["indoor_m3"],
                                         arr["irr_area"], S3["tank"]["reserve_frac"], 0.5, rule, 365)
                res = res.reshape(len(sub), nd, ny, 7)
                ii = des.index.get_indexer(sub.index)
                for k, c in s23.VARS3.items():
                    acc3[k][ii] += res[..., c]
                for k, c in s23.VARS2.items():
                    acc2[k][ii] += res[:, 0, :, c]
                m6 = res[0, 0, :, 6]
            miss[iu] += m6
            npts[iu] += 1
        for k in s23.VARS3:
            A3[k][iu, pos] = acc3[k]
        for k in s23.VARS2:
            A2[k][iu, pos] = acc2[k]
    ds = xr.Dataset(
        {**{k: (("ua", "design", "depth_mm", "year"), A3[k]) for k in s23.VARS3},
         **{k: (("ua", "design", "year"), A2[k]) for k in s23.VARS2},
         "missing_point_days": (("ua", "year"), miss),
         "n_points": (("ua",), npts)},
        coords={"ua": np.asarray(uas, str), "design": names, "depth_mm": depths, "year": years})
    m, exp, mem = name.split(".")[:3]
    ds.attrs.update(member=name, model=m, scenario=exp, realisation=mem, et_rate=ET_RATE)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding={k: {"zlib": True, "complevel": 3} for k in ds.data_vars})
    tmp.replace(out)
    log.info("%s: %d urban areas, %.0f s", name, nU, time.time() - t0)


def summarise(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s = s.assign(cls=s.design.str[:2], variant=s.design.str.split("_", n=1).str[1])
    for (sc, cls, v), g in s.groupby(["scenario", "cls", "variant"]):
        r = g.ratio_late_median.dropna()
        rows.append(dict(scenario=sc, cls=cls, variant=v, n_ua=len(g), n_ua_with_design=len(r),
                         ratio_median=float(np.median(r)) if len(r) else np.nan,
                         ratio_p90=float(np.quantile(r, .9)) if len(r) else np.nan,
                         share_ratio_ge_1p25=float((r >= 1.25).mean()) if len(r) else np.nan,
                         share_ua_emerged=float((g.frac_emerged >= .5).mean()),
                         share_ua_lapsed=float((g.frac_lapsed >= .5).mean()),
                         d0_mm_median=float(g.d0_mm_median.median())))
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="simulate at most N members")
    ap.add_argument("--ua", nargs="*", default=None)
    a = ap.parse_args()
    inputs = s23.load_inputs()
    inputs["designs"] = variant_designs(inputs["designs"])
    sp = inputs["points"]
    todo = s23.pairs()
    r = pd.Series([n.split(".")[2] for n, _, _ in todo]).str.extract(r"r(\d+)", expand=False).astype(int)
    key = pd.Series([".".join(n.split(".")[:2]) for n, _, _ in todo])
    todo = [t for t, k in zip(todo, r == r.groupby(key).transform("min")) if k]
    log.info("main-ensemble members: %d; variants: %s; ET rate %.3f per C", len(todo),
             ", ".join(VARIANTS), ET_RATE)
    done, n_new = [], 0
    for name, h, f in todo:
        out = SIM / f"{name}.nc"
        if not out.exists():
            if a.limit and n_new >= a.limit:
                continue
            model_, scen, member = name.split(".")[:3]
            src = s28.monthly_from_cmip6(model_, member, scen) or s28.monthly_from_loca2(model_, member, scen, sp)
            if src is None:
                log.warning("%s: no model temperature; skipped", name)
                continue
            simulate(name, h, f, inputs, out, s28.make_dT_of(s28.warming_table(src[0])),
                     set(a.ua) if a.ua else None)
            n_new += 1
        done.append(out)
    if not done:
        log.warning("no simulations found")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    w = int(S3["periods"]["window_years"])
    target = float(S3["targets"]["reliability"])
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    met = pd.concat([s24.member_metrics(f, w, target, depths)[0].query("indicator == 'WS'") for f in done],
                    ignore_index=True)
    met.to_parquet(OUT / "member_metrics.parquet", index=False)
    s = s24.ensemble_summary(met)
    s.to_parquet(OUT / "ensemble_summary.parquet", index=False)
    t = summarise(s)
    t.to_csv(OUT / "summary.csv", index=False)
    for x in t.itertuples():
        log.info("%s %s %-12s urban areas with design %3d; storage ratio median %.3f (90th pct %.3f); "
                 ">= 1.25 in %.0f%%; emergence in >= 50%% of models in %.0f%% of urban areas",
                 x.scenario, x.cls, x.variant, x.n_ua_with_design, x.ratio_median, x.ratio_p90,
                 100 * x.share_ratio_ge_1p25, 100 * x.share_ua_emerged)
    ref = P["results"] / "emergence_transient" / "ensemble_summary.parquet"
    if ref.exists() and len(done) == len(todo):
        r28 = pd.read_parquet(ref)
        for sc in t.scenario.unique():
            a28 = r28[(r28.scenario == sc) & (r28.design == "SF2_irr1_wT") & (r28.indicator == "WS")]
            b = t[(t.scenario == sc) & (t.cls == "SF") & (t.variant == "ref_wT")].ratio_median.iloc[0]
            log.info("check %s: step 28 SF2 median ratio %.3f, this step (ref_wT) %.3f",
                     sc, a28.ratio_late_median.dropna().median(), b)
    log.info("done")


if __name__ == "__main__":
    main()
