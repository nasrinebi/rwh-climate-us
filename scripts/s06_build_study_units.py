"""Step 6. Define the study units and the climate sampling points.

  * Assigns every CONUS census tract to a 2020 urban area (tract centroid inside
    the urban-area polygon) and sums ACS population to each urban area.
  * Keeps urban areas with population >= study.min_urban_population.
  * Places sampling points at LOCA2 grid-cell centres (1/16 degree) inside each
    urban area; at most study.max_cells_per_urban_area cells are drawn at random
    (fixed seed), and small urban areas without a cell centre use the nearest
    cell to their representative point.
  * Links EPA CSO outfalls to urban areas and to census places.

Run after steps 2-4.

Outputs (data\\processed):
  urban_areas.parquet        study urban areas with population and region
  tract_urban_area.parquet   tract GEOID -> UACE20 (all CONUS tracts)
  study_points.parquet       climate sampling points (UACE20, point_id, lat, lon)
  cso_by_place.parquet       CSO outfalls and permits by census place and UA

    python scripts\\s06_build_study_units.py
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from common import CONUS_STATE_FIPS, get_logger, load_config, paths

cfg = load_config()
log = get_logger("s06_build_study_units", cfg)
P = paths(cfg)
EA = "EPSG:5070"  # CONUS Albers equal area

# LOCA2 grid (verified from the USGS GDP STAC metadata)
LOCA2_LAT0, LOCA2_LON0, LOCA2_STEP = 23.90625, 234.53125, 0.0625
LOCA2_NLAT, LOCA2_NLON = 474, 944

CENSUS_REGION = {  # state FIPS -> Census region
    **{s: "Northeast" for s in ["09", "23", "25", "33", "44", "50", "34", "36", "42"]},
    **{s: "Midwest" for s in ["17", "18", "26", "39", "55", "19", "20", "27", "29",
                               "31", "38", "46"]},
    **{s: "South" for s in ["10", "11", "12", "13", "24", "37", "45", "51", "54",
                             "01", "21", "28", "47", "05", "22", "40", "48"]},
    **{s: "West" for s in ["04", "08", "16", "30", "32", "35", "49", "56", "06",
                            "41", "53"]},
}


def loca2_cells_in(poly_ll) -> np.ndarray:
    """Return (lat, lon[-180,180]) of LOCA2 cell centres inside a polygon."""
    minx, miny, maxx, maxy = poly_ll.bounds
    i0 = max(0, int(np.floor((miny - LOCA2_LAT0) / LOCA2_STEP)))
    i1 = min(LOCA2_NLAT - 1, int(np.ceil((maxy - LOCA2_LAT0) / LOCA2_STEP)))
    j0 = max(0, int(np.floor((minx + 360 - LOCA2_LON0) / LOCA2_STEP)))
    j1 = min(LOCA2_NLON - 1, int(np.ceil((maxx + 360 - LOCA2_LON0) / LOCA2_STEP)))
    lat = LOCA2_LAT0 + LOCA2_STEP * np.arange(i0, i1 + 1)
    lon = LOCA2_LON0 + LOCA2_STEP * np.arange(j0, j1 + 1) - 360
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    pts = gpd.GeoSeries(gpd.points_from_xy(LO.ravel(), LA.ravel()), crs="EPSG:4326")
    inside = pts.within(poly_ll).to_numpy()
    return np.column_stack([LA.ravel()[inside], LO.ravel()[inside]])


def nearest_cell(lat, lon):
    i = int(round((lat - LOCA2_LAT0) / LOCA2_STEP))
    j = int(round((lon + 360 - LOCA2_LON0) / LOCA2_STEP))
    return LOCA2_LAT0 + LOCA2_STEP * i, LOCA2_LON0 + LOCA2_STEP * j - 360


def main():
    P["processed"].mkdir(parents=True, exist_ok=True)
    st = cfg["study"]
    ua = gpd.read_file(P["census"] / "tl_2023_us_uac20.zip").to_crs(EA)
    tr = gpd.read_file(P["census"] / "cb_2022_us_tract_500k.zip")
    tr = tr[tr["STATEFP"].isin(CONUS_STATE_FIPS)].to_crs(EA)
    acs = pd.read_parquet(P["acs"] / f"acs5_{cfg['census']['acs_year']}_tract.parquet")
    log.info("urban areas %d, CONUS tracts %d, ACS tracts %d", len(ua), len(tr), len(acs))

    cen = tr[["GEOID", "STATEFP", "geometry"]].copy()
    cen["geometry"] = tr.representative_point()
    j = gpd.sjoin(cen, ua[["UACE20", "NAME20", "geometry"]], how="left",
                  predicate="within").drop(columns="index_right")
    j = j.drop_duplicates("GEOID")
    j = j.merge(acs[["GEOID", "pop_total"]], on="GEOID", how="left")
    j[["GEOID", "STATEFP", "UACE20", "NAME20", "pop_total"]].to_parquet(
        P["processed"] / "tract_urban_area.parquet", index=False)
    unmatched = acs.loc[~acs.GEOID.isin(tr.GEOID), "pop_total"].sum()
    log.info("ACS population in tracts missing from the 2022 boundary file: %.0f",
             unmatched)

    g = j.dropna(subset=["UACE20"]).groupby("UACE20")
    pop = g["pop_total"].sum()
    state = g.apply(lambda d: d.groupby("STATEFP")["pop_total"].sum().idxmax(),
                    include_groups=False)
    keep = pop[pop >= st["min_urban_population"]].index
    uas = ua[ua["UACE20"].isin(keep)].copy()
    uas["population"] = uas["UACE20"].map(pop)
    uas["main_state_fips"] = uas["UACE20"].map(state)
    uas["region"] = uas["main_state_fips"].map(CENSUS_REGION)
    uas["area_km2"] = uas.geometry.area / 1e6
    log.info("study urban areas: %d with %.1f M people (%.1f%% of CONUS ACS population)",
             len(uas), uas.population.sum() / 1e6,
             100 * uas.population.sum() / acs.pop_total.sum())
    uas.to_crs("EPSG:4326").to_parquet(P["processed"] / "urban_areas.parquet")

    rng = np.random.default_rng(st["random_seed"])
    rows = []
    for _, u in uas.to_crs("EPSG:4326").iterrows():
        cells = loca2_cells_in(u.geometry)
        if len(cells) == 0:
            rp = u.geometry.representative_point()
            cells = np.array([nearest_cell(rp.y, rp.x)])
            how = "nearest"
        else:
            how = "inside"
        if len(cells) > st["max_cells_per_urban_area"]:
            cells = cells[rng.choice(len(cells), st["max_cells_per_urban_area"],
                                     replace=False)]
        for k, (la, lo) in enumerate(cells):
            rows.append(dict(UACE20=u.UACE20, point_id=f"{u.UACE20}_{k:02d}",
                             lat=round(float(la), 5), lon=round(float(lo), 5),
                             selection=how))
    pts = pd.DataFrame(rows)
    pts.to_parquet(P["processed"] / "study_points.parquet", index=False)
    log.info("sampling points: %d (%d urban areas used the nearest cell)",
             len(pts), int((pts.selection == "nearest").groupby(pts.UACE20).any().sum()))

    # CSO outfalls -> places and urban areas
    cso = pd.read_parquet(P["epa_cso"] / "cso_outfalls.parquet")
    cso = cso.dropna(subset=["PF_LAT", "PF_LON"])
    cso = gpd.GeoDataFrame(cso, geometry=gpd.points_from_xy(cso.PF_LON, cso.PF_LAT),
                           crs="EPSG:4326").to_crs(EA)
    pl = gpd.read_file(P["census"] / "cb_2022_us_place_500k.zip").to_crs(EA)
    c = gpd.sjoin(cso, pl[["GEOID", "NAME", "STATEFP", "geometry"]], how="left",
                  predicate="within").drop(columns="index_right")
    c = gpd.sjoin(c, ua[["UACE20", "geometry"]], how="left",
                  predicate="within").drop(columns="index_right")
    agg = (c.groupby(["GEOID", "NAME", "STATEFP"], dropna=False)
             .agg(n_outfalls=("NPDES_ID", "size"), n_permits=("NPDES_ID", "nunique"),
                  UACE20=("UACE20", lambda s: s.mode().iat[0] if s.notna().any() else None))
             .reset_index())
    agg.to_parquet(P["processed"] / "cso_by_place.parquet", index=False)
    log.info("CSO outfalls with coordinates %d; inside a census place %d; places %d",
             len(c), int(c.GEOID.notna().sum()), int(agg.GEOID.notna().sum()))


if __name__ == "__main__":
    main()
