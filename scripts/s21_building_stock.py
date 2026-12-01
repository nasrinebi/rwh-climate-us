"""Stage 3, step 21. Building stock: roof catchment classes per urban area and
building counts per census tract.

Classes (from USA Structures OCC_CLS and PRIM_OCC):
  SF  residential single-family dwellings and manufactured homes
  MF  residential multifamily dwellings
  NR  commercial, industrial, government, education and assembly buildings, and
      residential group quarters (temporary lodging, nursing homes, dormitories),
      whose occupants are not in the ACS household population
  XX  residential with unclassified use, agriculture, utility and miscellaneous,
      mixed use and unclassified (excluded from the simulations, reported)

For each urban area and class, the footprint-area distribution is split into
tertiles; the median of each tertile is the representative roof area used in
the simulations, so each representative stands for one third of the buildings
of that class.

Buildings are assigned to census tracts from CENSUSCODE (block or block-group
code; the first 11 digits are the tract GEOID). Where fewer than 95% of an
urban area's codes match a 2022 tract, tracts are assigned by point in polygon.

    python scripts\\s21_building_stock.py

Outputs:
  data\\processed\\roof_classes.parquet     UACE20, cls, n, roof_m2_total, tertile limits, representative roofs
  data\\processed\\tract_buildings.parquet  GEOID, UACE20, cls, tertile, n, roof_m2
  results\\qc\\occupancy_values.csv          national counts of OCC_CLS x PRIM_OCC
"""
from __future__ import annotations

import re

import geopandas as gpd
import numpy as np
import pandas as pd

from common import get_logger, load_config, paths

cfg = load_config()
log = get_logger("s21_building_stock", cfg)
P = paths(cfg)
NR_CLASSES = {"commercial", "industrial", "government", "education", "assembly"}


SF_PRIM = {"single family dwelling", "manufactured home"}
GROUP_QUARTERS = {"temporary lodging", "nursing home", "institutional dormitory"}


def classify(occ: pd.Series, prim: pd.Series) -> np.ndarray:
    o = occ.fillna("").str.strip().str.lower()
    p = prim.fillna("").str.strip().str.lower()
    cls = np.full(len(o), "XX", dtype=object)
    res = o.eq("residential").to_numpy()
    cls[res & p.isin(SF_PRIM).to_numpy()] = "SF"
    cls[res & p.str.contains("multi", regex=False).to_numpy()] = "MF"
    cls[res & p.isin(GROUP_QUARTERS).to_numpy()] = "NR"
    cls[o.isin(NR_CLASSES).to_numpy()] = "NR"
    return cls


def tract_from_code(code: pd.Series) -> pd.Series:
    s = code.astype(str).str.replace(r"\D", "", regex=True)
    return s.where(s.str.len() >= 11).str[:11]


def main():
    q = [0.1667, 0.5, 0.8333]
    files = sorted((P["usa_structures"] / "by_ua").glob("*.parquet"))
    tracts_ok = set(pd.read_parquet(P["processed"] / "tract_urban_area.parquet",
                                    columns=["GEOID"]).GEOID)
    tr_poly = None
    occ_counts = []
    roof_rows, tract_rows = [], []
    for k, f in enumerate(files, 1):
        df = pd.read_parquet(f, columns=None)
        ua = f.stem
        if df.empty:
            log.warning("%s: no buildings", ua)
            continue
        df = df[pd.to_numeric(df["SQMETERS"], errors="coerce") > 0].copy()
        df["SQMETERS"] = df["SQMETERS"].astype(float)
        occ_counts.append(df.groupby([df.OCC_CLS.fillna("NA"), df.PRIM_OCC.fillna("NA")])
                          .size().rename("n"))
        df["cls"] = classify(df["OCC_CLS"], df["PRIM_OCC"])
        df["GEOID"] = tract_from_code(df.get("CENSUSCODE", pd.Series(index=df.index, dtype=str)))
        match = df["GEOID"].isin(tracts_ok).mean()
        if match < 0.95:
            if tr_poly is None:
                tr_poly = gpd.read_file(P["census"] / "cb_2022_us_tract_500k.zip")[["GEOID", "geometry"]]
                tr_poly = tr_poly.to_crs("EPSG:4326")
            pts = gpd.GeoDataFrame(df[[]], geometry=gpd.points_from_xy(df.LONGITUDE, df.LATITUDE),
                                   crs="EPSG:4326")
            j = gpd.sjoin(pts, tr_poly, how="left", predicate="within")
            j = j[~j.index.duplicated()]
            df["GEOID"] = j["GEOID"].reindex(df.index)
            log.info("%s: CENSUSCODE matched %.1f%% of tracts; used point in polygon "
                     "(now %.1f%%)", ua, 100 * match, 100 * df.GEOID.isin(tracts_ok).mean())
        for c, g in df.groupby("cls"):
            a = g["SQMETERS"].to_numpy()
            lim = np.quantile(a, [1 / 3, 2 / 3])
            rep = np.quantile(a, q)
            roof_rows.append({"UACE20": ua, "cls": c, "n": len(a), "roof_m2_total": a.sum(),
                              "t1_m2": lim[0], "t2_m2": lim[1],
                              "rep1_m2": rep[0], "rep2_m2": rep[1], "rep3_m2": rep[2]})
            ter = np.digitize(a, lim)  # 0, 1, 2
            t = (pd.DataFrame({"GEOID": g["GEOID"].to_numpy(), "tertile": ter, "roof_m2": a})
                 .groupby(["GEOID", "tertile"], dropna=False)
                 .agg(n=("roof_m2", "size"), roof_m2=("roof_m2", "sum")).reset_index())
            t["UACE20"], t["cls"] = ua, c
            tract_rows.append(t)
        if k % 25 == 0 or k == len(files):
            log.info("[%d/%d] %s: %d buildings", k, len(files), ua, len(df))
    roof = pd.DataFrame(roof_rows)
    roof.to_parquet(P["processed"] / "roof_classes.parquet", index=False)
    tb = pd.concat(tract_rows, ignore_index=True)
    tb.to_parquet(P["processed"] / "tract_buildings.parquet", index=False)
    oc = pd.concat(occ_counts).groupby(level=[0, 1]).sum().sort_values(ascending=False)
    (P["results"] / "qc").mkdir(parents=True, exist_ok=True)
    oc.to_csv(P["results"] / "qc" / "occupancy_values.csv")
    tot = roof.groupby("cls")[["n", "roof_m2_total"]].sum()
    tot["share_n"] = tot.n / tot.n.sum()
    log.info("national totals by class:\n%s", tot.to_string())
    log.info("buildings without a tract: %d", int(tb.loc[tb.GEOID.isna(), "n"].sum()))
    log.info("top occupancy values:\n%s", oc.head(25).to_string())


if __name__ == "__main__":
    main()
