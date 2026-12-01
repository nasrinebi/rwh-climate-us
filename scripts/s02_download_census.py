"""Step 2. Census geography (2020 urban areas, 2022 tracts and places) and
American Community Survey 5-year tract estimates.

Outputs (under data\\raw\\census and data\\raw\\acs):
  tl_2023_us_uac20.zip          2020 Census urban areas (TIGER/Line 2023)
  cb_2022_us_tract_500k.zip     census tracts, cartographic boundary 1:500k
  cb_2022_us_place_500k.zip     incorporated places and CDPs, 1:500k
  acs5_<year>_tract.parquet     selected ACS variables for every CONUS tract

    python scripts\\s02_download_census.py
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from common import (CONUS_STATE_FIPS, USER_AGENT, download, get_logger,
                    load_config, paths, write_manifest)

cfg = load_config()
log = get_logger("s02_download_census", cfg)
P = paths(cfg)

GEO = {
    "tl_2023_us_uac20.zip": "https://www2.census.gov/geo/tiger/TIGER2023/UAC/tl_2023_us_uac20.zip",
    "cb_2022_us_tract_500k.zip": "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_tract_500k.zip",
    "cb_2022_us_place_500k.zip": "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_place_500k.zip",
}

# ACS 5-year detailed-table variables (estimates, suffix E)
ACS_VARS = {
    "B01003_001E": "pop_total",
    "B11001_001E": "households",
    "B25010_001E": "avg_household_size",
    "B25003_001E": "tenure_total", "B25003_002E": "owner_occ", "B25003_003E": "renter_occ",
    "B25024_001E": "units_total", "B25024_002E": "units_1_detached",
    "B25024_003E": "units_1_attached", "B25024_004E": "units_2",
    "B25024_005E": "units_3_4", "B25024_006E": "units_5_9",
    "B25024_007E": "units_10_19", "B25024_008E": "units_20_49",
    "B25024_009E": "units_50_plus", "B25024_010E": "units_mobile",
    "B25024_011E": "units_boat_rv",
    "B19013_001E": "median_hh_income",
    "B03002_001E": "race_total", "B03002_003E": "nh_white", "B03002_004E": "nh_black",
    "B03002_006E": "nh_asian", "B03002_012E": "hispanic",
}


def census_json(s: requests.Session, url: str, params: dict, label: str):
    """GET a Census API table. The API sometimes answers with an HTML page
    (for example a request-limit or key message) and HTTP 200; the start of
    such a reply is logged so the cause is visible. Returns None for 204."""
    last = ""
    for attempt in range(6):
        try:
            r = s.get(url, params=params, timeout=180)
        except requests.RequestException as e:
            last = str(e)
            log.warning("%s attempt %d: %s", label, attempt + 1, e)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 204:
            return None
        body = r.text.strip()
        if r.ok and body.startswith("["):
            return r.json()
        last = f"HTTP {r.status_code}, {r.headers.get('Content-Type', '?')}: {body[:400]!r}"
        log.warning("%s attempt %d returned no data. %s", label, attempt + 1, last)
        low = body.lower()
        if "key" in low and ("invalid" in low or "not valid" in low or "missing" in low):
            raise RuntimeError(
                "The Census API rejected the request because of the API key. "
                "Get a free key at https://api.census.gov/data/key_signup.html, "
                "activate it from the e-mail, and put it in config.yml under "
                f"census: api_key. Reply was: {body[:300]}")
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"{label}: no data after 6 attempts. Last reply: {last}")


def fetch_acs(year: int, key: str) -> pd.DataFrame:
    base = f"https://api.census.gov/data/{year}/acs/acs5"
    cache = P["acs"] / "by_state"
    cache.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    if not key:
        log.info("no Census API key set; requests without a key are rate limited")
    frames = []
    for st in CONUS_STATE_FIPS:
        f = cache / f"acs5_{year}_{st}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
            continue
        params = {"get": "NAME," + ",".join(ACS_VARS), "for": "tract:*",
                  "in": f"state:{st}"}
        if key:
            params["key"] = key
        rows = census_json(s, base, params, f"ACS state {st}")
        if rows is None:
            raise RuntimeError(f"ACS state {st}: the API returned no rows (HTTP 204)")
        df = pd.DataFrame(rows[1:], columns=rows[0])
        df.to_parquet(f, index=False)
        frames.append(df)
        log.info("ACS %s: %d tracts", st, len(df))
        time.sleep(1.0)
    df = pd.concat(frames, ignore_index=True)
    df["GEOID"] = df["state"] + df["county"] + df["tract"]
    df = df.rename(columns=ACS_VARS)
    for c in ACS_VARS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
        # Census API codes for unavailable estimates are large negatives
        df.loc[df[c] < -100000, c] = pd.NA
    return df


def main():
    P["census"].mkdir(parents=True, exist_ok=True)
    P["acs"].mkdir(parents=True, exist_ok=True)
    for name, url in GEO.items():
        download(url, P["census"] / name, log)
    write_manifest(P["census"], log)

    year = int(cfg["census"]["acs_year"])
    out = P["acs"] / f"acs5_{year}_tract.parquet"
    if out.exists():
        log.info("ACS file exists: %s", out)
    else:
        df = fetch_acs(year, cfg["census"].get("api_key", ""))
        df.to_parquet(out, index=False)
        log.info("ACS saved: %d tracts, population %.0f", len(df),
                 df["pop_total"].sum())
    # quality checks
    df = pd.read_parquet(out)
    assert df["GEOID"].str.len().eq(11).all(), "tract GEOIDs must have 11 digits"
    assert df["GEOID"].is_unique, "duplicate tract GEOIDs"
    log.info("ACS check: %d tracts, %d with zero population, CONUS population %.1f M",
             len(df), int((df.pop_total == 0).sum()), df.pop_total.sum() / 1e6)
    write_manifest(P["acs"], log)


if __name__ == "__main__":
    main()
