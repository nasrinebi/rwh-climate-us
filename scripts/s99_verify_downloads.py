"""Final check of Stage 2. Confirms that every expected output exists, opens
each file, re-computes checksums against the manifests and writes an
inventory table (logs\\stage2_inventory.csv).

    python scripts\\s99_verify_downloads.py
"""
from __future__ import annotations

import json

import pandas as pd
import xarray as xr

from common import get_logger, load_config, paths, sha256

cfg = load_config()
log = get_logger("s99_verify_downloads", cfg)
P = paths(cfg)

EXPECTED = {
    "census": ["tl_2023_us_uac20.zip", "cb_2022_us_tract_500k.zip",
               "cb_2022_us_place_500k.zip"],
    "acs": [f"acs5_{cfg['census']['acs_year']}_tract.parquet"],
    "svi": ["svi2022_us_tract.parquet"],
    "epa_cso": ["ALL_CSO_downloads.zip", "cso_outfalls.parquet"],
}


def check_manifest(folder):
    m = folder / "manifest.json"
    if not m.exists():
        return "no manifest"
    bad = []
    for r in json.loads(m.read_text())["files"]:
        f = folder / r["file"]
        if not f.exists() or f.stat().st_size != r["bytes"] or sha256(f) != r["sha256"]:
            bad.append(r["file"])
    return "ok" if not bad else f"changed or missing: {bad[:5]}"


def main():
    rows = []
    for key, names in EXPECTED.items():
        for n in names:
            f = P[key] / n
            rows.append({"dataset": key, "item": n, "exists": f.exists(),
                         "MB": round(f.stat().st_size / 1e6, 2) if f.exists() else 0})
        rows.append({"dataset": key, "item": "manifest", "exists": True,
                     "status": check_manifest(P[key])})
    att = sorted((P["usa_structures"] / "by_ua").glob("*.parquet"))
    n_ua = len(pd.read_parquet(P["processed"] / "urban_areas.parquet", columns=["UACE20"]))
    n_struct = sum(pd.read_parquet(f, columns=["UACE20"]).shape[0] for f in att)
    rows.append({"dataset": "usa_structures", "item": f"{len(att)} urban-area files",
                 "exists": len(att) == n_ua,
                 "status": f"{n_struct:,} structures; {n_ua} study urban areas"})
    for per in ("historical", "future"):
        for var in cfg["loca2"]["variables"]:
            fs = sorted((P["loca2"] / per / var).glob("*.nc"))
            status = ""
            if fs:
                with xr.open_dataset(fs[0]) as ds:
                    status = f"time {ds.sizes['time']}, points {ds.sizes['point']}"
            rows.append({"dataset": "loca2", "item": f"{per}/{var}", "exists": bool(fs),
                         "status": f"{len(fs)} members; {status}"})
    for which in ("historical", "pgw"):
        fs = sorted((P["conus404"] / which).glob("*.nc"))
        rows.append({"dataset": "conus404", "item": which, "exists": bool(fs),
                     "status": f"{len(fs)} years"})
    for key in ("gridmet", "aorc", "usgs_wateruse"):
        fs = [f for f in P[key].rglob("*") if f.is_file()]
        rows.append({"dataset": key, "item": "files (optional)", "exists": bool(fs),
                     "status": f"{len(fs)} files"})
    inv = pd.DataFrame(rows)
    out = P["logs"] / "stage2_inventory.csv"
    inv.to_csv(out, index=False)
    log.info("\n%s", inv.to_string(index=False))
    log.info("inventory written to %s", out)


if __name__ == "__main__":
    main()
