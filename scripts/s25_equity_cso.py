"""Stage 3, step 25. Distribution of the design-rule changes across census
tracts (social vulnerability) and large-storm roof runoff retention in urban
areas with combined sewer overflow (CSO) outfalls.

Equity. Climate enters at the urban-area scale (pooled sampling points), so
tract differences within an urban area come from the building stock: the
mix of single-family and multifamily buildings and of small, medium and large
roofs (tertiles). For every tract, the ensemble-median outcomes of its
residential designs are averaged with building counts as weights. Results
are reported nationally by CDC/ATSDR SVI 2022 quartile (RPL_THEMES) and as a
within-urban-area contrast (most vulnerable quartile minus least vulnerable
quartile, computed inside each urban area, then summarised across urban
areas). Persons per single-family building by tract is reported as a
covariate; the simulations use urban-area occupancy.

CSO. For each urban area containing at least one CSO outfall, the volume of
roof runoff generated and retained on large-storm days is computed per
building and scaled by the building counts of each class and roof tertile.

    python scripts\\s25_equity_cso.py

Outputs (results\\equity, results\\cso):
  tract_outcomes.parquet, svi_quartile_summary.csv, within_ua_contrast.csv,
  cso_retention_members.parquet, cso_ua_summary.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from common import CODE_DIR, get_logger, load_config, paths

cfg = load_config()
S3 = yaml.safe_load(open(CODE_DIR / "config_stage3.yml", encoding="utf-8"))
log = get_logger("s25_equity_cso", cfg)
P = paths(cfg)
CASES = ["indoor", "irr1_w0", "irr1_wT"]  # irr1_wT: irrigation with each model's warming (step 28)
METRICS = ["ratio_late_median", "share_ratio_ge_1p25", "frac_lapsed", "frac_emerged", "lam_late_median",
           "frac_target_unattainable"]


def wmedian(df: pd.DataFrame, keys: list, c: str, w: str) -> pd.Series:
    """Weighted median of column c by keys; inf (storage beyond the simulated
    range) is a valid, largest value; NaN carries no weight."""
    d = df[keys + [c, w]].copy()
    d = d[d[c].notna() & (d[w] > 0)].sort_values(keys + [c])
    if d.empty:
        return pd.Series(dtype=float)
    cw = d.groupby(keys, observed=True)[w].cumsum()
    tot = d.groupby(keys, observed=True)[w].transform("sum")
    return d[cw >= 0.5 * tot].groupby(keys, observed=True)[c].first()


def wavg(df: pd.DataFrame, keys: list, cols: list, w: str) -> pd.DataFrame:
    """Weighted means of cols by keys (NaN values carry no weight), plus the
    total weight as n_buildings. Storage ratios (columns starting 'ratio_')
    are summarised by the weighted median, because a ratio beyond the
    simulated range is stored as inf."""
    parts = {}
    ww = df[w].astype(float)
    means = [c for c in cols if not c.startswith("ratio_")]
    for c in means:
        v = df[c].astype(float)
        ok = v.notna() & (ww > 0)
        parts[f"{c}__vw"] = (v * ww).where(ok, 0.0)
        parts[f"{c}__w"] = ww.where(ok, 0.0)
    t = pd.DataFrame(parts)
    for k in keys:
        t[k] = df[k].to_numpy()
    g = t.groupby(keys, observed=True).sum()
    out = pd.DataFrame({c: g[f"{c}__vw"] / g[f"{c}__w"].replace(0, np.nan) for c in means},
                       index=g.index)
    for c in cols:
        if c.startswith("ratio_"):
            out[c] = wmedian(df, keys, c, w).reindex(out.index)
    out["n_buildings"] = df.groupby(keys, observed=True)[w].sum().astype(float)
    return out.reset_index()[keys + cols + ["n_buildings"]]


def equity():
    s = pd.read_parquet(P["results"] / "emergence" / "ensemble_summary.parquet")
    tr = P["results"] / "emergence_transient" / "ensemble_summary.parquet"
    if tr.exists():
        t = pd.read_parquet(tr)
        s = pd.concat([s, t[t.design.str.endswith("_irr1_wT")]], ignore_index=True)
        log.info("equity includes the irrigation designs with model warming (step 28)")
    else:
        log.info("step 28 results not found; equity uses the rainfall-only designs")
    tb = pd.read_parquet(P["processed"] / "tract_buildings.parquet")
    tb = tb[tb.cls.isin(["SF", "MF"]) & tb.GEOID.notna()].copy()
    tb["rep"] = tb.tertile.astype(int) + 1
    svi = pd.read_parquet(P["svi"] / "svi2022_us_tract.parquet")
    svi = svi.rename(columns={"FIPS": "GEOID"})
    svi.loc[svi.RPL_THEMES < 0, "RPL_THEMES"] = np.nan  # -999 = not computed
    occ = pd.read_parquet(P["processed"] / "tract_occupancy.parquet")[["GEOID", "persons_per_SF"]]
    uao = pd.read_parquet(P["processed"] / "ua_occupancy.parquet")[["UACE20", "persons_per_SF"]]
    rows = []
    for case in CASES:
        for (sc, ind), g in s[s.design.str.endswith(case)].groupby(["scenario", "indicator"]):
            g = g.assign(cls=g.design.str[:2], rep=g.design.str[2].astype(int),
                         share_ratio_ge_1p25=np.where(g.ratio_late_median.notna(),
                                                      (g.ratio_late_median >= 1.25).astype(float), np.nan))
            j = tb.merge(g[["UACE20", "cls", "rep"] + METRICS], on=["UACE20", "cls", "rep"], how="inner")
            t = wavg(j, ["UACE20", "GEOID"], METRICS, "n")
            jsf = j[j.cls == "SF"].assign(n_small=lambda d: d.n.where(d.rep == 1, 0))
            sf = jsf.groupby("GEOID")[["n", "n_small", "roof_m2"]].sum()
            sf = pd.DataFrame({"share_SF_small_roof": sf.n_small / sf.n,
                               "sf_roof_mean_m2": sf.roof_m2 / sf.n}).reset_index()
            t = t.merge(sf, on="GEOID", how="left")
            t["scenario"], t["indicator"], t["case"] = sc, ind, case
            rows.append(t)
    tr = pd.concat(rows, ignore_index=True)
    tr = tr.merge(svi[["GEOID", "RPL_THEMES", "E_TOTPOP"]], on="GEOID", how="left")
    tr = tr.merge(occ, on="GEOID", how="left").merge(
        uao.rename(columns={"persons_per_SF": "ua_persons_per_SF"}), on="UACE20", how="left")
    tr["persons_per_SF_rel"] = tr.persons_per_SF / tr.ua_persons_per_SF
    tr["svi_q"] = pd.cut(tr.RPL_THEMES, [0, .25, .5, .75, 1.0], labels=[1, 2, 3, 4],
                         include_lowest=True)
    out = P["results"] / "equity"
    out.mkdir(parents=True, exist_ok=True)
    tr.to_parquet(out / "tract_outcomes.parquet", index=False)
    cols = METRICS + ["share_SF_small_roof", "sf_roof_mean_m2", "persons_per_SF_rel"]
    q = wavg(tr.dropna(subset=["svi_q"]), ["scenario", "indicator", "case", "svi_q"], cols, "n_buildings")
    q.to_csv(out / "svi_quartile_summary.csv", index=False)
    # within-urban-area contrast Q4 - Q1
    w = wavg(tr.dropna(subset=["svi_q"]), ["scenario", "indicator", "case", "UACE20", "svi_q"],
             cols, "n_buildings")
    piv = w.pivot_table(index=["scenario", "indicator", "case", "UACE20"], columns="svi_q",
                        values=cols, observed=True)
    con = []
    for c in cols:
        if (c, 4) in piv.columns and (c, 1) in piv.columns:
            d = (piv[(c, 4)] - piv[(c, 1)]).rename("diff").reset_index()
            d["metric"] = c
            con.append(d)
    con = pd.concat(con, ignore_index=True)
    cs = (con.dropna().groupby(["scenario", "indicator", "case", "metric"])["diff"]
             .agg(n_ua="size", median="median", q25=lambda x: x.quantile(.25),
                  q75=lambda x: x.quantile(.75), share_positive=lambda x: float((x > 0).mean()))
             .reset_index())
    cs.to_csv(out / "within_ua_contrast.csv", index=False)
    r = cs[(cs.indicator == "WS") & (cs.case == "indoor")]
    for _, x in r.iterrows():
        log.info("within-UA Q4-Q1 %s %s: median %.3f (IQR %.3f to %.3f), %d urban areas",
                 x.scenario, x.metric, x["median"], x.q25, x.q75, x.n_ua)


def cso():
    cp = pd.read_parquet(P["processed"] / "cso_by_place.parquet").dropna(subset=["UACE20"])
    uas = sorted(cp.UACE20.unique())
    if not uas:
        log.warning("no CSO outfalls inside study urban areas")
        return
    tb = pd.read_parquet(P["processed"] / "tract_buildings.parquet")
    nb = tb.groupby(["UACE20", "cls", "tertile"]).n.sum()
    files = sorted(f for f in (P["results"] / "sim" / "loca2").glob("*.nc")
                   if not f.name.endswith(".tmp.nc"))
    b0, b1 = S3["periods"]["baseline"]
    rows = []
    for f in files:
        with xr.open_dataset(f) as ds:
            keep = [u for u in ds.ua.values.astype(str) if u in uas]
            if not keep:
                continue
            d = ds.sel(ua=keep)
            npts = d.n_points.astype(float)
            for per, (y0, y1) in (("base", (b0, b1)), ("mid", (2036, 2065)), ("late", (2071, 2100))):
                x = d.sel(year=slice(y0, y1))
                ny = x.sizes["year"]
                ib = (x.inflow_big_m3.sum("year") / ny / npts)            # per building, m3/yr
                rb = ((x.inflow_big_m3 - x.spill_big_m3).sum("year") / ny / npts)
                it = (x.inflow_m3.sum("year") / ny / npts)
                df = xr.Dataset({"inflow_big": ib.broadcast_like(rb), "retained_big": rb,
                                 "inflow_total": it.broadcast_like(rb)}).to_dataframe().reset_index()
                df["period"] = per
                df["member"], df["model"], df["scenario"] = ds.attrs["member"], ds.attrs["model"], ds.attrs["scenario"]
                df["realisation"] = ds.attrs["realisation"]
                rows.append(df[["member", "model", "scenario", "realisation", "period", "ua", "design",
                                "depth_mm", "inflow_big", "retained_big", "inflow_total"]])
    if not rows:
        return
    m = pd.concat(rows, ignore_index=True).rename(columns={"ua": "UACE20"})
    m["cls"], m["rep"] = m.design.str[:2], m.design.str[2].astype(int)
    m["n_buildings"] = nb.reindex(pd.MultiIndex.from_arrays([m.UACE20, m.cls, m.rep - 1])).to_numpy()
    out = P["results"] / "cso"
    out.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out / "cso_retention_members.parquet", index=False)
    # urban-area totals: SF and MF indoor demand, NR demand = 1.0 x mean runoff
    sel = m[m.design.str.endswith("_indoor") | m.design.str.endswith("_nr1")].copy()
    sel["V_big"] = sel.inflow_big * sel.n_buildings
    sel["V_ret"] = sel.retained_big * sel.n_buildings
    sel["r"] = sel.realisation.str.extract(r"r(\d+)", expand=False).astype(float)
    sel = sel[sel.r == sel.groupby(["model", "scenario"]).r.transform("min")]
    tot = (sel.groupby(["scenario", "model", "period", "UACE20", "depth_mm"])[["V_big", "V_ret"]]
              .sum().reset_index())
    tot["ER"] = tot.V_ret / tot.V_big
    summ = (tot.groupby(["scenario", "period", "UACE20", "depth_mm"])
               .agg(n_models=("model", "nunique"), V_big_Mm3_median=("V_big", lambda x: x.median() / 1e6),
                    V_ret_Mm3_median=("V_ret", lambda x: x.median() / 1e6), ER_median=("ER", "median"),
                    ER_q25=("ER", lambda x: x.quantile(.25)), ER_q75=("ER", lambda x: x.quantile(.75)))
               .reset_index())
    summ = summ.merge(cp.groupby("UACE20").agg(n_outfalls=("n_outfalls", "sum"),
                                               places=("NAME", lambda x: "; ".join(sorted(set(x.dropna().astype(str))))))
                      .reset_index(), on="UACE20", how="left")
    summ.to_csv(out / "cso_ua_summary.csv", index=False)
    log.info("urban areas with CSO outfalls: %d in the outfall table, %d among the simulated "
             "study urban areas; summary rows %d", len(uas), summ.UACE20.nunique(), len(summ))


def main():
    equity()
    cso()
    log.info("done")


if __name__ == "__main__":
    main()
