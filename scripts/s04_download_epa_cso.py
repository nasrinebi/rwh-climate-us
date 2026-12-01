"""Step 4. EPA National Combined Sewer Overflow (CSO) Inventory from ECHO.

The ZIP contains ALL_CSO_DOWNLOADS.csv (one row per permitted CSO outfall;
fields documented at https://echo.epa.gov/tools/data-downloads/cso-inventory-summary).
ECHO updates this file weekly, so the download date is recorded.

Output: data\\raw\\epa_cso\\ALL_CSO_downloads.zip and cso_outfalls.parquet

    python scripts\\s04_download_epa_cso.py
"""
from __future__ import annotations

import datetime as dt
import zipfile

import pandas as pd

from common import download, get_logger, load_config, paths, write_manifest

cfg = load_config()
log = get_logger("s04_download_epa_cso", cfg)
P = paths(cfg)
URL = "https://echo.epa.gov/files/echodownloads/ALL_CSO_downloads.zip"


def main():
    d = P["epa_cso"]
    zpath = download(URL, d / "ALL_CSO_downloads.zip", log)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        log.info("zip contents: %s", names)
        csv = [n for n in names if n.lower().endswith(".csv")][0]
        with z.open(csv) as f:
            df = pd.read_csv(f, dtype=str, encoding="latin-1")
    for c in ("PF_LAT", "PF_LON", "FACILITY_LAT", "FACILITY_LON",
              "PERMIT_DESIGN_FLOW", "PERMIT_AVG_FLOW"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["download_date"] = dt.date.today().isoformat()
    df.to_parquet(d / "cso_outfalls.parquet", index=False)
    n_perm = df["NPDES_ID"].nunique() if "NPDES_ID" in df else -1
    n_xy = int(df[["PF_LAT", "PF_LON"]].notna().all(axis=1).sum()) if "PF_LAT" in df else -1
    log.info("CSO rows %d, permits %d, outfalls with coordinates %d, states %s",
             len(df), n_perm, n_xy, sorted(df.get("STATE_CODE", pd.Series()).dropna().unique()))
    write_manifest(d, log)


if __name__ == "__main__":
    main()
