"""Step 5. FEMA/ORNL USA Structures building footprints (structures larger than
450 ft2), downloaded state by state and reduced to the attributes the study
needs (no polygons), which cuts storage from about 95 GB to a few GB.

Source listing: https://disasters.geoplatform.gov/USA_Structures/
(one ZIP of a file geodatabase per state, about 42 GB in total).

Outputs:
  data\\raw\\usa_structures\\zips\\<state zip>          (kept unless --delete-zips)
  data\\raw\\usa_structures\\attributes\\<ST>.parquet    one row per structure

Examples (Miniforge Prompt):
  python scripts\\s05_download_usa_structures.py --list
  python scripts\\s05_download_usa_structures.py --states VA DC MD
  python scripts\\s05_download_usa_structures.py --all --delete-zips

Footprint area (SQMETERS) is the horizontal projection of the roof, which is the
catchment area relevant to rainfall capture. Roof pitch, material and gutter
connection are not in the data; see docs for the assumptions used instead.
"""
from __future__ import annotations

import argparse
import re
import zipfile

import numpy as np
import pandas as pd
import pyogrio
import requests

from common import (STATE_ABBR, USER_AGENT, download, get_logger, load_config,
                    paths, write_manifest)

cfg = load_config()
log = get_logger("s05_download_usa_structures", cfg)
P = paths(cfg)
LISTING = "https://disasters.geoplatform.gov/USA_Structures/"
KEEP = ["UUID", "OCC_CLS", "PRIM_OCC", "SEC_OCC", "SQMETERS", "HEIGHT",
        "LATITUDE", "LONGITUDE", "CENSUSCODE", "FIPS", "IMAGE_DATE",
        "VAL_METHOD", "SOURCE"]
CONUS = set(STATE_ABBR.values())


def list_state_zips() -> dict:
    r = requests.get(LISTING, headers={"User-Agent": USER_AGENT}, timeout=120)
    html = r.text
    # keep a copy of the page for diagnosis
    (P["logs"] / "usa_structures_listing.html").write_text(html, encoding="utf-8")
    # full URLs anywhere in the page (href="...", href='...', JavaScript, plain text)
    urls = set(re.findall(r"https?://[^\s\"'<>()]+?\.zip", html, flags=re.I))
    # relative links in href attributes
    for h in re.findall(r"href\s*=\s*[\"']([^\"']+?\.zip)[\"']", html, flags=re.I):
        urls.add(h if h.lower().startswith("http") else requests.compat.urljoin(LISTING, h))
    log.info("listing page: HTTP %s, %d characters, %d ZIP links", r.status_code,
             len(html), len(urls))
    out = {}
    for url in urls:
        m = re.search(r"([A-Z]{2})\.zip$", url.split("/")[-1], flags=re.I)
        if m and m.group(1).upper() in CONUS:
            st = m.group(1).upper()
            # keep the newest deliverable if several exist for a state
            if st not in out or url.split("/")[-1] > out[st].split("/")[-1]:
                out[st] = url
    if not out:
        log.error("no state ZIP links recognised; the page was saved to "
                  "logs\\usa_structures_listing.html for inspection")
    return dict(sorted(out.items()))


def reduce_state(zpath, st):
    out = P["usa_structures"] / "attributes" / f"{st}.parquet"
    if out.exists():
        log.info("%s already reduced", st)
        return out
    gdb_dir = P["interim"] / "usa_structures_unzip" / st
    gdb_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(gdb_dir)
    gdbs = [p for p in gdb_dir.rglob("*.gdb") if p.is_dir()]
    if not gdbs:
        raise RuntimeError(f"no .gdb found in {zpath}")
    layers = pyogrio.list_layers(gdbs[0])
    layer = max(layers, key=lambda r: (r[1] or "").lower().startswith("multipolygon")
                or (r[1] or "").lower().startswith("polygon"))[0]
    info = pyogrio.read_info(gdbs[0], layer=layer)
    cols = [c for c in KEEP if c in info["fields"]]
    log.info("%s: layer %s, %d features, fields used %s", st, layer,
             info["features"], cols)
    df = pyogrio.read_dataframe(gdbs[0], layer=layer, columns=cols,
                                read_geometry=False)
    # geometry-based check of SQMETERS on a sample (equal-area projection)
    g = pyogrio.read_dataframe(gdbs[0], layer=layer, columns=["SQMETERS"],
                               max_features=2000)
    a = g.to_crs("EPSG:5070").geometry.area.to_numpy()
    rel = np.nanmedian(np.abs(a - g["SQMETERS"].to_numpy()) / g["SQMETERS"].to_numpy())
    log.info("%s: median relative difference SQMETERS vs polygon area (n=%d): %.3f",
             st, len(g), rel)
    df["state"] = st
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    # remove the unzipped geodatabase (large); the ZIP remains the archive copy
    for f in sorted(gdb_dir.rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    gdb_dir.rmdir()
    log.info("%s: %d structures, roof area %.1f km2, occupancy classes %s", st,
             len(df), df["SQMETERS"].sum() / 1e6,
             df["OCC_CLS"].value_counts().to_dict() if "OCC_CLS" in df else "n/a")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--states", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--delete-zips", action="store_true")
    a = ap.parse_args()
    zips = list_state_zips()
    log.info("found %d CONUS state files", len(zips))
    if a.list or not (a.states or a.all):
        for st, u in zips.items():
            log.info("%s  %s", st, u)
        missing = sorted(CONUS - set(zips))
        if missing:
            log.warning("states not found in listing: %s", missing)
        return
    if not zips:
        return
    todo = sorted(zips) if a.all else [s.upper() for s in a.states]
    for st in todo:
        if st not in zips:
            log.error("no file for %s", st)
            continue
        z = download(zips[st], P["usa_structures"] / "zips" / zips[st].split("/")[-1], log)
        reduce_state(z, st)
        if a.delete_zips:
            z.unlink()
    att = P["usa_structures"] / "attributes"
    if att.exists():
        write_manifest(att, log)


if __name__ == "__main__":
    main()
