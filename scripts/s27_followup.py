"""Stage 4, step 27. Additional analyses of the step 23 and 24 results.

A. Stormwater performance of the water-supply design. Runoff capture (RC) and
   large-storm retention (ER) cannot reach 0.8 at any simulated depth for most
   indoor-demand designs, because the tank empties only as fast as the demand
   draws on it. Here RC and ER are evaluated at d0_WS, the storage that met
   0.8 water-supply reliability in 1981-2010, for 1981-2010, 2036-2065 and
   2071-2100, with the large-storm volume retained per building.

B. Warming and design storage. For the irrigation designs, the storage needed
   at each warming step is compared with the 0 C design of the same building:
     d0(dT) / d0(0)        warming alone, 1981-2010 rainfall
     d_late(dT) / d0(0)    warming with the 2071-2100 rainfall of the member
   and lam_late(dT) at d0(0) is the 2071-2100 reliability of the 0 C design if
   the demand of the dT step applies.

C. Rainfall signal. Change from 1981-2010 to 2071-2100 in seasonal rainfall,
   wet-day frequency (>= 1 mm), mean dry-spell length and the wet-day 95th
   percentile, pooled over the points of each urban area, per member. Used to
   interpret where and why the designs change.

    python scripts\\s27_followup.py

Outputs (results\\followup): cobenefit_members.parquet, warming_members.parquet,
  rain_signal_members.parquet, and summary_*.csv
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
log = get_logger("s27_followup", cfg)
P = paths(cfg)
OUT = P["results"] / "followup"
WIN = {"base": (1981, 2010), "mid": (2036, 2065), "late": (2071, 2100)}
SEASONS = {"DJF": (335, 59), "MAM": (60, 151), "JJA": (152, 243), "SON": (244, 334)}


def sim_files():
    return sorted(f for f in (P["results"] / "sim" / "loca2").glob("*.nc")
                  if not f.name.endswith(".tmp.nc"))


def window_ratio(num, den, years, y0, y1):
    m = (years >= y0) & (years <= y1)
    a, b = num[..., m].sum(-1), den[..., m].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def cobenefit_and_warming(metrics: pd.DataFrame):
    depths = np.asarray(S3["tank"]["storage_mm"], float)
    ws = metrics[metrics.indicator == "WS"].set_index(["member", "UACE20", "design"])
    rows, wrows = [], []
    for f in sim_files():
        ds = xr.open_dataset(f)
        name = ds.attrs["member"]
        U, nD, nd, ny = ds.yield_m3.shape
        years = ds.year.values
        uas = ds.ua.values.astype(str)
        des = ds.design.values.astype(str)
        key = pd.MultiIndex.from_arrays([np.full(U * nD, name), np.repeat(uas, nD), np.tile(des, U)])
        d0 = ws.d0_mm.reindex(key).to_numpy()
        Y = ds.yield_m3.values.astype(float)
        D = np.repeat(ds.demand_m3.values[:, :, None, :], nd, 2).astype(float)
        Sp = ds.spill_m3.values.astype(float)
        I = np.repeat(ds.inflow_m3.values[:, :, None, :], nd, 2).astype(float)
        Sb = ds.spill_big_m3.values.astype(float)
        Ib = np.repeat(ds.inflow_big_m3.values[:, :, None, :], nd, 2).astype(float)
        npts = np.repeat(ds.n_points.values.astype(float), nD)
        out = dict(member=name, model=ds.attrs["model"], scenario=ds.attrs["scenario"],
                   realisation=ds.attrs["realisation"], UACE20=key.get_level_values(1),
                   design=key.get_level_values(2), d0_ws_mm=d0)
        for w, (y0, y1) in WIN.items():
            ny_w = ((years >= y0) & (years <= y1)).sum()
            rc = window_ratio(I - Sp, I, years, y0, y1).reshape(U * nD, nd)
            er = window_ratio(Ib - Sb, Ib, years, y0, y1).reshape(U * nD, nd)
            ret = ((Ib - Sb)[..., (years >= y0) & (years <= y1)].sum(-1).reshape(U * nD, nd)
                   / ny_w / np.maximum(npts, 1)[:, None])
            out[f"RC_{w}"] = em.value_at_depth(rc, depths, d0)
            out[f"ER_{w}"] = em.value_at_depth(er, depths, d0)
            out[f"retained_big_m3_per_bldg_yr_{w}"] = em.value_at_depth(ret, depths, d0)
            out[f"inflow_big_m3_per_bldg_yr_{w}"] = (Ib[:, :, 0][..., (years >= y0) & (years <= y1)]
                                                    .sum(-1).reshape(-1) / ny_w / np.maximum(npts, 1))
        df = pd.DataFrame(out)
        rows.append(df[np.isfinite(df.d0_ws_mm)])
        # warming: water-supply reliability of the 0 C design under the demand of each step
        lam = {w: window_ratio(Y, D, years, *WIN[w]).reshape(U * nD, nd) for w in ("base", "late")}
        dl = pd.Series(np.arange(U * nD), index=key)
        for dT in S3["demand"]["warming_steps_c"]:
            if dT == 0:
                continue
            for cls in ("SF", "MF"):
                for k in (1, 2, 3):
                    d0n, dTn = f"{cls}{k}_irr1_w0", f"{cls}{k}_irr1_w{dT:g}"
                    if d0n not in des or dTn not in des:
                        continue
                    i0 = dl.reindex(pd.MultiIndex.from_arrays([np.full(U, name), uas, np.full(U, d0n)])).to_numpy()
                    iT = dl.reindex(pd.MultiIndex.from_arrays([np.full(U, name), uas, np.full(U, dTn)])).to_numpy()
                    dd = d0[i0]
                    wrows.append(pd.DataFrame({
                        "member": name, "model": ds.attrs["model"], "scenario": ds.attrs["scenario"],
                        "realisation": ds.attrs["realisation"], "UACE20": uas, "cls": cls, "rep": k,
                        "warming_c": dT, "d0_w0_mm": dd, "d0_wT_mm": d0[iT],
                        "d_late_wT_mm": ws.d_late_mm.reindex(pd.MultiIndex.from_arrays(
                            [np.full(U, name), uas, np.full(U, dTn)])).to_numpy(),
                        "lam_base_wT_at_d0w0": em.value_at_depth(lam["base"][iT], depths, dd),
                        "lam_late_wT_at_d0w0": em.value_at_depth(lam["late"][iT], depths, dd)}))
        ds.close()
        log.info("co-benefit and warming: %s", name)
    cb = pd.concat(rows, ignore_index=True)
    wm = pd.concat(wrows, ignore_index=True)
    wm["ratio_warming_only"] = wm.d0_wT_mm / wm.d0_w0_mm
    wm["ratio_warming_and_rain"] = wm.d_late_wT_mm / wm.d0_w0_mm
    return cb, wm


def dry_spell_mean(wet: np.ndarray) -> float:
    """Mean length of runs of dry days (False) in a boolean series."""
    d = np.diff(np.concatenate([[1], wet.astype(np.int8), [1]]))
    starts, ends = np.where(d == -1)[0], np.where(d == 1)[0]
    return float((ends - starts).mean()) if starts.size else np.nan


def rain_signal():
    sys.path.insert(0, str(CODE_DIR / "scripts"))
    import s23_simulate as s23
    sp = pd.read_parquet(P["processed"] / "study_points.parquet")
    rows = []
    for name, h, f in s23.pairs():
        rain, yr, doy, pts = s23.load_series(h, f, 1981, 2100)
        ua_of = sp.set_index("point_id").UACE20.reindex(pts).to_numpy()
        res = {}
        for w in ("base", "late"):
            m = (yr >= WIN[w][0]) & (yr <= WIN[w][1])
            r = rain[m].astype(float)
            nyr = WIN[w][1] - WIN[w][0] + 1
            d = doy[m]
            out = {"annual_mm": np.nansum(r, 0) / nyr}
            for s, (a, b) in SEASONS.items():
                sel = (d >= a) | (d <= b) if a > b else (d >= a) & (d <= b)
                out[f"{s}_mm"] = np.nansum(r[sel], 0) / nyr
            wet = r >= 1.0
            out["wet_day_frac"] = wet.mean(0)
            jja = (d >= 152) & (d <= 243)
            out["dry_spell_mean_d"] = np.array([dry_spell_mean(wet[:, j]) for j in range(r.shape[1])])
            out["JJA_dry_spell_mean_d"] = np.array([dry_spell_mean(wet[jja, j]) for j in range(r.shape[1])])
            out["wet_p95_mm"] = np.array([np.percentile(r[wet[:, j], j], 95) if wet[:, j].sum() > 30
                                          else np.nan for j in range(r.shape[1])])
            res[w] = pd.DataFrame(out).assign(UACE20=ua_of).groupby("UACE20").mean()
        df = res["base"].add_suffix("_base").join(res["late"].add_suffix("_late"))
        m_, exp, mem = name.split(".")[:3]
        df.insert(0, "realisation", mem)
        df.insert(0, "scenario", exp)
        df.insert(0, "model", m_)
        df.insert(0, "member", name)
        rows.append(df.reset_index())
        log.info("rain signal: %s", name)
    return pd.concat(rows, ignore_index=True)


def first_member(df):
    r = df.realisation.str.extract(r"r(\d+)", expand=False).astype(float)
    return df[r == r.groupby([df.model, df.scenario]).transform("min")]


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_parquet(P["results"] / "emergence" / "member_metrics.parquet")
    cb, wm = cobenefit_and_warming(metrics)
    cb.to_parquet(OUT / "cobenefit_members.parquet", index=False)
    wm.to_parquet(OUT / "warming_members.parquet", index=False)
    cbm = first_member(cb)
    cbm = cbm.assign(case=cbm.design.str.split("_", n=1).str[1], cls=cbm.design.str[:2])
    s = (cbm.groupby(["scenario", "cls", "case"])
            [["d0_ws_mm", "RC_base", "RC_late", "ER_base", "ER_late",
              "retained_big_m3_per_bldg_yr_base", "retained_big_m3_per_bldg_yr_late",
              "inflow_big_m3_per_bldg_yr_base", "inflow_big_m3_per_bldg_yr_late"]]
            .median().reset_index())
    s.to_csv(OUT / "summary_cobenefit.csv", index=False)
    for _, x in s[s.case.isin(["indoor", "irr1_w0", "nr1"])].iterrows():
        log.info("%s %s %s at d0_WS (median %.1f mm): RC %.3f -> %.3f, ER %.3f -> %.3f "
                 "(1981-2010 -> 2071-2100)", x.scenario, x.cls, x.case, x.d0_ws_mm,
                 x.RC_base, x.RC_late, x.ER_base, x.ER_late)
    wmm = first_member(wm)
    t = (wmm.groupby(["scenario", "cls", "warming_c"])
            .agg(n=("UACE20", "size"),
                 ratio_warming_only=("ratio_warming_only", "median"),
                 ratio_warming_and_rain=("ratio_warming_and_rain", "median"),
                 lam_base_wT_at_d0w0=("lam_base_wT_at_d0w0", "median"),
                 lam_late_wT_at_d0w0=("lam_late_wT_at_d0w0", "median"),
                 share_below_0p75=("lam_late_wT_at_d0w0", lambda x: float((x < 0.75).mean())))
            .reset_index())
    t.to_csv(OUT / "summary_warming.csv", index=False)
    for _, x in t.iterrows():
        log.info("%s %s +%.1f C: storage ratio, warming only %.3f, warming and 2071-2100 rain %.3f; "
                 "0 C design reliability with this demand, 1981-2010 rain %.3f, 2071-2100 rain %.3f "
                 "(share < 0.75: %.2f)", x.scenario, x.cls, x.warming_c, x.ratio_warming_only,
                 x.ratio_warming_and_rain, x.lam_base_wT_at_d0w0, x.lam_late_wT_at_d0w0,
                 x.share_below_0p75)
    rs = rain_signal()
    rs.to_parquet(OUT / "rain_signal_members.parquet", index=False)
    rm = first_member(rs)
    cols = ["annual_mm", "DJF_mm", "MAM_mm", "JJA_mm", "SON_mm", "wet_day_frac",
            "dry_spell_mean_d", "JJA_dry_spell_mean_d", "wet_p95_mm"]
    ch = rm[["scenario", "UACE20", "model"]].copy()
    for c in cols:
        ch[c] = rm[f"{c}_late"] / rm[f"{c}_base"] - 1
    q = ch.groupby(["scenario", "UACE20"])[cols].median().reset_index()
    q.to_csv(OUT / "summary_rain_signal_ua.csv", index=False)
    for sc, g in q.groupby("scenario"):
        log.info("%s rain change 2071-2100 vs 1981-2010, median over urban areas of the model median: %s",
                 sc, ", ".join(f"{c} {100 * g[c].median():+.1f}%" for c in cols))
    log.info("done")


if __name__ == "__main__":
    main()
