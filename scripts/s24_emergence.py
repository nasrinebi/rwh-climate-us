"""Stage 3, step 24. Design-rule lapse and time of emergence.

For every simulated member, urban area, design and indicator:
  indicators  WS  water-supply reliability   sum(yield) / sum(demand)
              RC  runoff-capture reliability  1 - sum(spill) / sum(inflow)
              ER  large-storm retention       1 - sum(spill) / sum(inflow) on large-storm days
  d0          storage depth (mm over the roof) at which the 1981-2010 value
              reaches the target (0.8), interpolated in log(depth)
  lam_mid, lam_late   30-year value at d0 in 2036-2065 and 2071-2100
  lapse_first         first 30-year window (end year) with value < target at d0
  lapse_persistent    end year of the window from which the value stays < target
  lapse_sig           as lapse_persistent, but the value must stay below
                      target - 2 x noise30 (a shortfall larger than the internal
                      variability of a 30-year value); used in the ensemble summary
  d_mid, d_late       depth needed to meet the target in those windows; ratio = d / d0
  toe                 time of emergence of the forced change at d0 (end year of
                      the 30-year window; NaN = not emerged by 2071-2100)

Ensemble statistics use one member per model and scenario (the lowest
realisation number). The CESM2-LENS members (if simulated) give a direct
estimate of the internal variability of 30-year values, which is compared
with the noise estimated from each member's residuals.

    python scripts\\s24_emergence.py

Outputs (results\\emergence):
  member_metrics.parquet, ensemble_summary.parquet, lens_noise_check.parquet,
  traj\\<member>.nc   30-year values and signal at d0 for every window
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from common import CODE_DIR, get_logger, load_config, paths

sys.path.insert(0, str(CODE_DIR))
from rasp import emergence as em  # noqa: E402

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s24_emergence", cfg)
P = paths(cfg)
IND = ("WS", "RC", "ER")
MAX_MISSING = 0.05  # urban-area years with more missing point-days are not used in the fit
LENS = "CESM2-LENS"


def ratio_parts(ds: xr.Dataset, ind: str):
    """Numerator and denominator of the indicator, both (ua, design, depth, year)."""
    nd = ds.sizes["depth_mm"]
    if ind == "WS":
        num = ds.yield_m3.values.astype(float)
        den = np.repeat(ds.demand_m3.values[:, :, None, :], nd, axis=2).astype(float)
    elif ind == "RC":
        inf = np.repeat(ds.inflow_m3.values[:, :, None, :], nd, axis=2).astype(float)
        num, den = inf - ds.spill_m3.values, inf
    else:
        inf = np.repeat(ds.inflow_big_m3.values[:, :, None, :], nd, axis=2).astype(float)
        num, den = inf - ds.spill_big_m3.values, inf
    return num, den


def safe_div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def member_metrics(path, w, target, depths):
    ds = xr.open_dataset(path)
    U, nD, nd, ny = ds.yield_m3.shape
    years = ds.year.values
    end_years = years[w - 1:]
    days = np.array([366 if pd.Timestamp(int(y), 1, 1).is_leap_year else 365 for y in years])
    npts = ds.n_points.values.astype(float)
    mfrac = ds.missing_point_days.values / (np.maximum(npts, 1)[:, None] * days[None, :])
    valid_y = mfrac <= MAX_MISSING
    iw = {k: int(np.where(end_years == e)[0][0]) for k, e in (("mid", 2065), ("late", 2100))
          if e in end_years}
    rows, traj = [], {}
    for ind in IND:
        num, den = ratio_parts(ds, ind)
        lam30 = safe_div(em.window_sums(num, w), em.window_sums(den, w))  # (U,nD,nd,nW)
        ann = safe_div(num, den)
        N = U * nD
        l30 = lam30.reshape(N, nd, -1)
        d0, flag = em.depth_at_target(l30[:, :, 0], depths, target)
        at_d0 = em.value_at_depth(l30, depths, d0)
        first, pers = em.lapse_years(at_d0, end_years, target)
        ann_d0 = em.value_at_depth(ann.reshape(N, nd, ny), depths, d0)
        valid = np.repeat(valid_y, nD, axis=0)
        e = em.emergence(ann_d0, years, valid, w, tuple(S3["periods"]["baseline"]),
                         S3["targets"]["polynomial_order"], S3["targets"]["emergence_sn"])
        _, lsig = em.lapse_years(at_d0, end_years,
                                 target - S3["targets"]["emergence_sn"] * e["noise30"])
        out = dict(d0_mm=d0, d0_flag=flag, lapse_first=first, lapse_persistent=pers,
                   lapse_sig=lsig,
                   toe=e["toe"], noise30=e["noise30"], sigma_annual=e["sigma_annual"],
                   r1=e["r1"], n_eff=e["n_eff"], lam0_at_max_depth=l30[:, -1, 0])
        for k, j in iw.items():
            dk, fk = em.depth_at_target(l30[:, :, j], depths, target)
            out[f"lam_{k}"] = at_d0[:, j]
            out[f"d_{k}_mm"] = dk
            out[f"d_{k}_flag"] = fk
            out[f"ratio_{k}"] = dk / d0
            out[f"signal_{k}"] = e["signal"][:, j]
        df = pd.DataFrame(out)
        df.insert(0, "indicator", ind)
        df.insert(0, "design", np.tile(ds.design.values.astype(str), U))
        df.insert(0, "UACE20", np.repeat(ds.ua.values.astype(str), nD))
        df["frac_years_screened"] = np.repeat(1 - valid_y.mean(axis=1), nD)
        df = df[np.isfinite(l30[:, 0, 0])]  # designs absent in an urban area
        rows.append(df)
        traj[ind] = (at_d0.reshape(U, nD, -1), e["signal"].reshape(U, nD, -1))
    t = xr.Dataset({"lam30_at_d0": (("indicator", "ua", "design", "window_end"),
                                    np.stack([traj[i][0] for i in IND]).astype(np.float32)),
                    "signal": (("indicator", "ua", "design", "window_end"),
                               np.stack([traj[i][1] for i in IND]).astype(np.float32))},
                   coords={"indicator": list(IND), "ua": ds.ua.values, "design": ds.design.values,
                           "window_end": end_years})
    attrs = dict(ds.attrs)
    ds.close()
    m = pd.concat(rows, ignore_index=True)
    for k in ("member", "model", "scenario", "realisation"):
        m.insert(0, k, attrs.get(k, ""))
    return m, t


def lens_check(files, metrics, w, depths):
    lens = [f for f in files if f.stem.split(".")[0] == LENS]
    if len(lens) < 3:
        log.info("CESM2-LENS check skipped (%d members simulated)", len(lens))
        return None
    mm = metrics[metrics.model == LENS]
    dc = mm.groupby(["UACE20", "design", "indicator"]).d0_mm.median()
    out = []
    for ind in IND:
        per_member, noise = [], []
        for f in lens:
            ds = xr.open_dataset(f)
            U, nD, nd, ny = ds.yield_m3.shape
            years = ds.year.values
            num, den = ratio_parts(ds, ind)
            key = pd.MultiIndex.from_arrays([np.repeat(ds.ua.values.astype(str), nD),
                                             np.tile(ds.design.values.astype(str), U),
                                             np.full(U * nD, ind)])
            d = dc.reindex(key).to_numpy()
            l30 = safe_div(em.window_sums(num, w), em.window_sums(den, w)).reshape(U * nD, nd, -1)
            ann = safe_div(num, den).reshape(U * nD, nd, ny)
            per_member.append(em.value_at_depth(l30, depths, d))
            a = em.value_at_depth(ann, depths, d)
            e = em.emergence(a, years, np.isfinite(a), w, tuple(S3["periods"]["baseline"]),
                             S3["targets"]["polynomial_order"], S3["targets"]["emergence_sn"])
            noise.append(e["noise30"])
            ds.close()
        x = np.stack(per_member)  # (M, N, nW)
        sd_lens = np.sqrt(np.nanmean(np.nanvar(x, axis=0, ddof=1), axis=1))
        nz = np.nanmedian(np.stack(noise), axis=0)
        out.append(pd.DataFrame({"UACE20": key.get_level_values(0), "design": key.get_level_values(1),
                                 "indicator": ind, "depth_mm": d, "n_members": len(lens),
                                 "sd30_across_members": sd_lens, "noise30_residual_median": nz,
                                 "ratio_residual_to_lens": nz / sd_lens}))
    r = pd.concat(out, ignore_index=True).dropna(subset=["sd30_across_members"])
    log.info("CESM2-LENS check (%d members): residual-based noise / across-member SD, median %.2f "
             "[5th-95th %.2f-%.2f]", len(lens), r.ratio_residual_to_lens.median(),
             *r.ratio_residual_to_lens.quantile([.05, .95]))
    return r


def ensemble_summary(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["r"] = m.realisation.str.extract(r"r(\d+)", expand=False).astype(float)
    first = m.groupby(["model", "scenario"]).r.transform("min")
    main = m[m.r == first].copy()
    # where the target cannot be met at the largest depth in 2071-2100 although it
    # was met in 1981-2010, the storage ratio is beyond the simulated range: inf
    beyond = main.d0_mm.notna() & (main.get("d_late_flag", 0) == 2)
    main["ratio_late"] = np.where(beyond, np.inf, main.ratio_late)
    main["late_beyond_range"] = beyond.astype(float)

    def med_year(s):
        v = np.where(np.isnan(s), np.inf, s)
        q = np.median(v)
        return q if np.isfinite(q) else np.nan

    g = main.groupby(["scenario", "UACE20", "design", "indicator"])
    s = g.agg(n_models=("model", "nunique"),
              d0_mm_median=("d0_mm", "median"),
              frac_target_unattainable=("d0_flag", lambda x: float((x == 2).mean())),
              ratio_late_median=("ratio_late", "median"),
              frac_late_beyond_range=("late_beyond_range", "mean"),
              ratio_late_q25=("ratio_late", lambda x: x.quantile(.25)),
              ratio_late_q75=("ratio_late", lambda x: x.quantile(.75)),
              lam_late_median=("lam_late", "median"),
              frac_emerged=("toe", lambda x: float(x.notna().mean())),
              toe_median=("toe", med_year),
              frac_lapsed=("lapse_sig", lambda x: float(x.notna().mean())),
              lapse_median=("lapse_sig", med_year),
              frac_lapsed_raw=("lapse_persistent", lambda x: float(x.notna().mean())),
              frac_signal_negative=("signal_late", lambda x: float((x < 0).mean())),
              noise30_median=("noise30", "median")).reset_index()
    return s


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slices of absent designs
    files = sorted(f for f in (P["results"] / "sim" / "loca2").glob("*.nc")
                   if not f.name.endswith(".tmp.nc"))
    if not files:
        raise FileNotFoundError("no simulation files; run s23_simulate.py first")
    w = int(S3["periods"]["window_years"])
    target = float(S3["targets"]["reliability"])
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    out = P["results"] / "emergence"
    (out / "traj").mkdir(parents=True, exist_ok=True)
    parts = []
    for k, f in enumerate(files, 1):
        m, t = member_metrics(f, w, target, depths)
        t.to_netcdf(out / "traj" / f.name, encoding={v: {"zlib": True} for v in t.data_vars})
        parts.append(m)
        log.info("[%d/%d] %s: %d rows", k, len(files), f.stem, len(m))
    metrics = pd.concat(parts, ignore_index=True)
    metrics.to_parquet(out / "member_metrics.parquet", index=False)
    s = ensemble_summary(metrics)
    s.to_parquet(out / "ensemble_summary.parquet", index=False)
    lc = lens_check(files, metrics, w, depths)
    if lc is not None:
        lc.to_parquet(out / "lens_noise_check.parquet", index=False)
    # brief national report for the log (single-family, median roof, indoor demand)
    for ind in IND:
        r = s[(s.design == "SF2_indoor") & (s.indicator == ind)]
        for sc, g in r.groupby("scenario"):
            log.info("%s %s SF2_indoor: %d urban areas; median depth ratio 2071-2100 %.2f; "
                     "share of urban areas where >= 50%% of models emerge %.2f; "
                     "where >= 50%% of models lapse %.2f",
                     ind, sc, len(g), g.ratio_late_median.median(),
                     float((g.frac_emerged >= 0.5).mean()), float((g.frac_lapsed >= 0.5).mean()))
    log.info("done")


if __name__ == "__main__":
    main()
