"""Stage 4, step 31. Buildings and residents in urban areas where the
1981-2010 irrigation design shows emergence or a large storage change.

For each scenario and residential roof tertile (SF1-3, MF1-3), an urban area
counts when at least half of the models show emergence of the change in
water-supply reliability of that design (step 28, with model warming) by the
end of a given 30-year window. The buildings of that class and tertile in the
urban area are then summed (USA Structures counts, step 21), and residents are
estimated with the occupancy used in the simulations (step 22): persons per
single-family building, and multifamily residents per m2 of footprint times
the footprint area. Urban-area population (ACS, step 6) is reported for the
urban areas where the median single-family design shows emergence.

    python scripts\\s31_exposure.py

Run after step 28. Outputs (results\\exposure):
  exposure_summary.csv   one row per scenario, case, window end and criterion
  exposure_by_ua.csv     urban-area flags and counts for SSP3-7.0, 2071-2100
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import get_logger, load_config, paths

cfg = load_config()
log = get_logger("s31_exposure", cfg)
P = paths(cfg)
WINDOWS = (2050, 2070, 2100)


def emerged_by(tm: pd.DataFrame, year: int) -> pd.DataFrame:
    """Urban area x design x scenario: True where >= 50% of models emerge by window end `year`."""
    x = tm.assign(e=tm.toe <= year)
    f = x.groupby(["scenario", "UACE20", "design"]).e.mean()
    return (f >= 0.5).rename("flag").reset_index()


def main():
    R = P["results"]
    tm = pd.read_parquet(R / "emergence_transient" / "member_metrics.parquet")
    tm = tm[tm.indicator == "WS"].copy()
    tm["r"] = tm.realisation.str.extract(r"r(\d+)", expand=False).astype(float)
    tm = tm[tm.r == tm.groupby(["model", "scenario"]).r.transform("min")]   # one member per model
    es = pd.read_parquet(R / "emergence_transient" / "ensemble_summary.parquet")
    es = es[es.indicator == "WS"]
    tb = pd.read_parquet(P["processed"] / "tract_buildings.parquet")
    tb = tb[tb.cls.isin(["SF", "MF"])]
    tb = tb.assign(rep=tb.tertile.astype(int) + 1)
    bu = tb.groupby(["UACE20", "cls", "rep"])[["n", "roof_m2"]].sum().reset_index()
    occ = pd.read_parquet(P["processed"] / "ua_occupancy.parquet")[["UACE20", "persons_per_SF", "persons_per_m2_MF"]]
    bu = bu.merge(occ, on="UACE20", how="left")
    bu["residents"] = np.where(bu.cls == "SF", bu.n * bu.persons_per_SF, bu.roof_m2 * bu.persons_per_m2_MF)
    bu["design_base"] = bu.cls + bu.rep.astype(str)
    try:
        ua = pd.read_parquet(P["processed"] / "urban_areas.parquet", columns=["UACE20", "population"])
    except Exception as e:  # population column missing in older files
        log.warning("urban-area population not read (%s)", e)
        ua = pd.DataFrame(columns=["UACE20", "population"])
    study = set(es.UACE20)
    bu = bu[bu.UACE20.isin(study)]
    tot_b = bu.groupby("cls").n.sum()
    tot_r = bu.residents.sum()
    tot_pop = ua[ua.UACE20.isin(study)].population.sum()
    log.info("study urban areas %d; single-family buildings %.2f M, multifamily %.2f M; "
             "estimated residents of these buildings %.1f M; urban-area population %.1f M",
             len(study), tot_b.get("SF", 0) / 1e6, tot_b.get("MF", 0) / 1e6, tot_r / 1e6, tot_pop / 1e6)
    rows, by_ua = [], None
    for case in ("irr1_w0", "irr1_wT"):
        for year in WINDOWS:
            fl = emerged_by(tm[tm.design.str.endswith(case)], year)
            fl["design_base"] = fl.design.str[:3]
            for sc, g in fl.groupby("scenario"):
                j = bu.merge(g[["UACE20", "design_base", "flag"]], on=["UACE20", "design_base"], how="left")
                j["flag"] = j.flag.fillna(False).astype(bool)
                sf2 = g[(g.design_base == "SF2") & g.flag].UACE20
                rows.append(dict(
                    scenario=sc, case=case, window_end=year, criterion="emergence in >= 50% of models",
                    n_ua_SF2=int(len(sf2)),
                    sf_buildings=float(j[j.flag & (j.cls == "SF")].n.sum()),
                    mf_buildings=float(j[j.flag & (j.cls == "MF")].n.sum()),
                    residents_est=float(j[j.flag].residents.sum()),
                    population_ua_SF2=float(ua[ua.UACE20.isin(sf2)].population.sum()),
                    share_sf_buildings=float(j[j.flag & (j.cls == "SF")].n.sum() / max(tot_b.get("SF", 0), 1))))
                if sc == "ssp370" and case == "irr1_wT" and year == 2100:
                    by_ua = j.groupby("UACE20").apply(
                        lambda d: pd.Series({"SF2_emerged": bool(d[(d.design_base == "SF2")].flag.any()),
                                             "buildings_emerged": d[d.flag].n.sum(),
                                             "buildings_total": d.n.sum()})).reset_index()
    # storage ratio >= 1.25 in 2071-2100 (multi-model median), with warming
    s = es[es.design.str.endswith("irr1_wT")].assign(design_base=lambda d: d.design.str[:3])
    for sc, g in s.groupby("scenario"):
        g = g.assign(flag=g.ratio_late_median >= 1.25)
        j = bu.merge(g[["UACE20", "design_base", "flag"]], on=["UACE20", "design_base"], how="left")
        j["flag"] = j.flag.fillna(False).astype(bool)
        sf2 = g[(g.design_base == "SF2") & g.flag].UACE20
        rows.append(dict(scenario=sc, case="irr1_wT", window_end=2100, criterion="storage ratio >= 1.25",
                         n_ua_SF2=int(len(sf2)),
                         sf_buildings=float(j[j.flag & (j.cls == "SF")].n.sum()),
                         mf_buildings=float(j[j.flag & (j.cls == "MF")].n.sum()),
                         residents_est=float(j[j.flag].residents.sum()),
                         population_ua_SF2=float(ua[ua.UACE20.isin(sf2)].population.sum()),
                         share_sf_buildings=float(j[j.flag & (j.cls == "SF")].n.sum() / max(tot_b.get("SF", 0), 1))))
    t = pd.DataFrame(rows)
    out = R / "exposure"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "exposure_summary.csv", index=False)
    if by_ua is not None:
        by_ua.to_csv(out / "exposure_by_ua.csv", index=False)
    for x in t.itertuples():
        log.info("%s %s window end %d, %s: SF2 urban areas %d; single-family buildings %.2f M (%.0f%%), "
                 "multifamily %.2f M; residents of these buildings %.1f M; population of the SF2 urban areas %.1f M",
                 x.scenario, x.case, x.window_end, x.criterion, x.n_ua_SF2, x.sf_buildings / 1e6,
                 100 * x.share_sf_buildings, x.mf_buildings / 1e6, x.residents_est / 1e6, x.population_ua_SF2 / 1e6)
    log.info("done")


if __name__ == "__main__":
    main()
