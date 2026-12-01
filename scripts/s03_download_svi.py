"""Step 3. CDC/ATSDR Social Vulnerability Index 2022, census tracts (attributes
only), from the CDC ArcGIS REST service (layer "SVI2022 US tract").

Output: data\\raw\\svi\\svi2022_us_tract.parquet

    python scripts\\s03_download_svi.py

If the service is unavailable, download the 2022 United States census-tract
CSV manually from https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html
and save it as data\\raw\\svi\\SVI_2022_US.csv; the script then converts it.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from common import USER_AGENT, get_logger, load_config, paths, write_manifest

cfg = load_config()
log = get_logger("s03_download_svi", cfg)
P = paths(cfg)
LAYER = ("https://onemap.cdc.gov/onemapservices/rest/services/SVI/"
         "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/MapServer/2")
FIELDS = ["FIPS", "ST_ABBR", "COUNTY", "E_TOTPOP", "E_HU", "RPL_THEMES",
          "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4", "EP_POV150",
          "EP_MINRTY", "EP_MUNIT", "EP_NOVEH", "E_MUNIT"]


def from_rest() -> pd.DataFrame:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    meta = s.get(LAYER, params={"f": "json"}, timeout=60).json()
    page = int(meta.get("maxRecordCount", 1000))
    n = s.get(LAYER + "/query", params={"where": "1=1", "returnCountOnly": "true",
                                        "f": "json"}, timeout=60).json()["count"]
    log.info("SVI layer: %d records, page size %d", n, page)
    rows = []
    for off in range(0, n, page):
        params = {"where": "1=1", "outFields": ",".join(FIELDS),
                  "returnGeometry": "false", "orderByFields": "FIPS",
                  "resultOffset": off, "resultRecordCount": page, "f": "json"}
        for attempt in range(5):
            try:
                js = s.get(LAYER + "/query", params=params, timeout=120).json()
                feats = js["features"]
                break
            except Exception as e:  # noqa: BLE001
                log.warning("offset %d attempt %d: %s", off, attempt + 1, e)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"SVI page at offset {off} failed")
        rows += [f["attributes"] for f in feats]
        log.info("SVI records %d / %d", len(rows), n)
    df = pd.DataFrame(rows)
    if len(df) != n:
        raise RuntimeError(f"expected {n} records, got {len(df)}")
    return df


def main():
    P["svi"].mkdir(parents=True, exist_ok=True)
    out = P["svi"] / "svi2022_us_tract.parquet"
    manual = P["svi"] / "SVI_2022_US.csv"
    if manual.exists():
        df = pd.read_csv(manual, dtype={"FIPS": str})[FIELDS]
        log.info("using manually downloaded CSV (%d rows)", len(df))
    else:
        df = from_rest()
    df["FIPS"] = df["FIPS"].astype(str).str.zfill(11)
    # SVI codes missing values as -999
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num] <= -999)
    assert df["FIPS"].is_unique
    df.to_parquet(out, index=False)
    log.info("SVI saved: %d tracts; RPL_THEMES missing for %d", len(df),
             int(df["RPL_THEMES"].isna().sum()))
    write_manifest(P["svi"], log)


if __name__ == "__main__":
    main()
