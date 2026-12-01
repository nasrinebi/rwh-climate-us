"""Step 5 (replacement). USA Structures building attributes for the study urban
areas, queried from FEMA's public ArcGIS feature service.

FEMA retired the state-by-state ZIP listing (disasters.geoplatform.gov/
USA_Structures/ now redirects to a Hub page without file links). The same
inventory is published as the ArcGIS Online item "USA Structures"
(id 0ec8512ad21e4bb987d7e848d14e7e24, checked annually for updates). This
script resolves the item to its feature service, then pages through the
structures inside each study urban area's bounding box, attributes only (no
polygons). Points are later assigned to the exact urban-area polygon with the
LATITUDE/LONGITUDE attributes.

Run after step 6 (it needs data\\processed\\urban_areas.parquet):
    python scripts\\s05b_query_usa_structures.py --info        (service details only)
    python scripts\\s05b_query_usa_structures.py --ua-limit 3  (test on 3 urban areas)
    python scripts\\s05b_query_usa_structures.py               (all study urban areas)

Output: data\\raw\\usa_structures\\by_ua\\<UACE20>.parquet (resumable; finished
urban areas are skipped) and logs\\usa_structures_service.json.
"""
from __future__ import annotations

import argparse
import json
import threading
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from common import USER_AGENT, get_logger, load_config, paths, write_manifest

cfg = load_config()
log = get_logger("s05b_query_usa_structures", cfg)
P = paths(cfg)
ITEM_ID = "0ec8512ad21e4bb987d7e848d14e7e24"
ITEM_URL = f"https://www.arcgis.com/sharing/rest/content/items/{ITEM_ID}"
WANT = ["UUID", "BUILD_ID", "OCC_CLS", "PRIM_OCC", "SEC_OCC", "SQMETERS", "HEIGHT",
        "LATITUDE", "LONGITUDE", "CENSUSCODE", "FIPS", "IMAGE_DATE", "VAL_METHOD"]
S = requests.Session()
S.headers.update({"User-Agent": USER_AGENT})


class ServiceQueryError(Exception):
    """The service answered with a JSON error (e.g. 'Unable to perform query')."""


_cool = {"until": 0.0}
_cool_lock = threading.Lock()


def _wait_cooldown():
    while True:
        with _cool_lock:
            wait = _cool["until"] - time.time()
        if wait <= 0:
            return
        time.sleep(min(wait, 5))


def _set_cooldown(sec):
    with _cool_lock:
        _cool["until"] = max(_cool["until"], time.time() + sec)


def get_json(url, params, label, method="get", attempts=10, raise_service_error=False):
    """Request with retries. Throttling or server trouble (HTTP 429/5xx or a
    reply that is not JSON) pauses ALL threads for a while and retries the same
    request. A JSON error from the service is retried, or raised as
    ServiceQueryError when raise_service_error is True (the caller then splits
    the tile)."""
    last = ""
    for attempt in range(attempts):
        _wait_cooldown()
        try:
            if method == "post":
                r = S.post(url, data=params, timeout=180)
            else:
                r = S.get(url, params=params, timeout=180)
        except requests.RequestException as e:
            last = str(e)[:200]
            log.warning("%s attempt %d: connection problem: %s", label, attempt + 1, last)
            _set_cooldown(min(120, 10 * (attempt + 1)))
            continue
        try:
            js = r.json()
        except ValueError:
            ra = r.headers.get("Retry-After")
            pause = int(ra) if ra and ra.isdigit() else min(180, 15 * (attempt + 1))
            last = f"HTTP {r.status_code}: {r.text[:120]!r}"
            log.warning("%s attempt %d: no JSON (%s); pausing all requests %d s",
                        label, attempt + 1, last, pause)
            _set_cooldown(pause)
            continue
        if "error" in js:
            last = json.dumps(js["error"])[:300]
            if raise_service_error:
                raise ServiceQueryError(last)
            log.warning("%s attempt %d: service error %s", label, attempt + 1, last)
            _set_cooldown(min(60, 5 * (attempt + 1)))
            continue
        return js
    raise RuntimeError(f"{label}: failed after {attempts} attempts ({last})")


def resolve_layer():
    item = get_json(ITEM_URL, {"f": "json"}, "item")
    url = item.get("url")
    if not url:
        raise RuntimeError(f"item {ITEM_ID} has no service URL: {json.dumps(item)[:400]}")
    svc = get_json(url, {"f": "json"}, "service")
    layers = svc.get("layers") or [{"id": 0}]
    lyr_url = url.rstrip("/") + f"/{layers[0]['id']}" if not url.rstrip("/").split("/")[-1].isdigit() else url
    lyr = get_json(lyr_url, {"f": "json"}, "layer")
    info = {"item_title": item.get("title"), "item_modified": item.get("modified"),
            "service_url": url, "layer_url": lyr_url, "layer_name": lyr.get("name"),
            "maxRecordCount": lyr.get("maxRecordCount"),
            "oid": lyr.get("objectIdField") or "OBJECTID",
            "supportsPagination": lyr.get("advancedQueryCapabilities", {}).get("supportsPagination"),
            "fields": [f["name"] for f in lyr.get("fields", [])]}
    (P["logs"] / "usa_structures_service.json").write_text(json.dumps(info, indent=1))
    return info


def _env(b):
    minx, miny, maxx, maxy = b
    return json.dumps({"xmin": minx, "ymin": miny, "xmax": maxx, "ymax": maxy,
                       "spatialReference": {"wkid": 4326}})


def _base(b, fields):
    return {"where": "1=1", "geometry": _env(b), "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
            "outFields": ",".join(fields), "returnGeometry": "false", "f": "json"}


def _split(b):
    minx, miny, maxx, maxy = b
    mx, my = (minx + maxx) / 2, (miny + maxy) / 2
    return [(minx, miny, mx, my), (mx, miny, maxx, my), (minx, my, mx, maxy), (mx, my, maxx, maxy)]


def query_area(info, geom, fields, label, workers=4):
    """Quadtree tiling: tiles are split until each holds fewer records than one
    page, then every tile is fetched with a single request (no deep offsets).
    Tiles that do not touch the urban-area polygon are skipped. Requests run in
    parallel. Buildings straddling tile edges are de-duplicated by OBJECTID."""
    from concurrent.futures import ThreadPoolExecutor
    from shapely.geometry import box

    page = int(info["maxRecordCount"] or 1000)
    limit = int(page * 0.9)
    url = info["layer_url"] + "/query"
    oid = info.get("oid", "OBJECTID")
    flds = list(dict.fromkeys([oid] + fields))

    def count(b):
        """Record count, or None if the service cannot count this tile (a
        count over a very large area can time out); such tiles are split."""
        try:
            return get_json(url, {**_base(b, flds), "returnCountOnly": "true"},
                            f"{label} count", "post", raise_service_error=True)["count"]
        except ServiceQueryError:
            return None

    def fetch(b):
        js = get_json(url, {**_base(b, flds), "resultRecordCount": page},
                      f"{label} tile", "post")
        return js.get("features", []), bool(js.get("exceededTransferLimit"))

    def offset_fetch(b, n):  # last resort for a tiny but very dense tile
        rows, off = [], 0
        while off < n:
            js = get_json(url, {**_base(b, flds), "resultOffset": off,
                                "resultRecordCount": page, "orderByFields": oid},
                          f"{label} dense tile offset {off}", "post")
            feats = js.get("features", [])
            if not feats:
                break
            rows += feats
            off += len(feats)
        return rows

    rows = {}
    # start from a grid of ~0.05 degree tiles (about 5 km), so that no single
    # request covers a whole metropolitan area
    minx, miny, maxx, maxy = geom.bounds
    step = 0.05
    xs = np.arange(minx, maxx, step)
    ys = np.arange(miny, maxy, step)
    level = [(x, y, min(x + step, maxx), min(y + step, maxy)) for x in xs for y in ys]
    n_req = 0
    with ThreadPoolExecutor(workers) as ex:
        while level:
            level = [b for b in level if box(*b).intersects(geom)]
            counts = list(ex.map(count, level))
            n_req += len(level)
            small, nxt = [], []
            for b, c in zip(level, counts):
                if c is None:
                    nxt += _split(b)
                    continue
                if c == 0:
                    continue
                if c <= limit:
                    small.append(b)
                elif (b[2] - b[0]) < 2e-4:
                    for f in offset_fetch(b, c):
                        rows[f["attributes"][oid]] = f["attributes"]
                else:
                    nxt += _split(b)
            for b, (feats, exceeded) in zip(small, ex.map(fetch, small)):
                n_req += 1
                if exceeded:
                    nxt += _split(b)
                    continue
                for f in feats:
                    rows[f["attributes"][oid]] = f["attributes"]
            log.info("   %s: %d buildings so far, %d tiles to split further, %d requests",
                     label, len(rows), len(nxt), n_req)
            level = nxt
    return pd.DataFrame(list(rows.values())), n_req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--ua-limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel requests to the service (default 4)")
    a = ap.parse_args()
    info = resolve_layer()
    log.info("service: %s | layer %s | max records %s | pagination %s",
             info["service_url"], info["layer_name"], info["maxRecordCount"],
             info["supportsPagination"])
    fields = [f for f in WANT if f in info["fields"]]
    missing = [f for f in WANT if f not in info["fields"]]
    log.info("fields used %s; not in service %s", fields, missing)
    if a.info:
        log.info("all service fields: %s", info["fields"])
        return
    if not {"SQMETERS", "LATITUDE", "LONGITUDE"} <= set(fields):
        raise RuntimeError("service lacks SQMETERS/LATITUDE/LONGITUDE; the service "
                           "description is in logs\\usa_structures_service.json")
    uaf = P["processed"] / "urban_areas.parquet"
    if not uaf.exists():
        log.error("%s not found. Run steps 2, 4 and 6 first "
                  "(s02_download_census, s04_download_epa_cso, s06_build_study_units).", uaf)
        return
    ua = gpd.read_parquet(uaf).to_crs("EPSG:4326")
    ua = ua.sort_values("population", ascending=False)
    if a.ua_limit:
        ua = ua.head(a.ua_limit)
    out_dir = P["usa_structures"] / "by_ua"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k, (_, u) in enumerate(ua.iterrows(), 1):
        out = out_dir / f"{u.UACE20}.parquet"
        if out.exists():
            continue
        t1 = time.time()
        df, n_req = query_area(info, u.geometry, fields, u.NAME20, a.workers)
        n = len(df)
        if len(df):
            pts = gpd.GeoSeries(gpd.points_from_xy(df.LONGITUDE, df.LATITUDE), crs="EPSG:4326")
            df = df[pts.within(u.geometry).to_numpy()].copy()
        df["UACE20"] = u.UACE20
        df.to_parquet(out, index=False)
        log.info("[%d/%d] %s: %d structures fetched (%d requests, %.1f min), %d inside "
                 "urban area, roof %.1f km2; %.0f min elapsed in total", k, len(ua),
                 u.NAME20, n, n_req, (time.time() - t1) / 60, len(df),
                 df["SQMETERS"].sum() / 1e6 if len(df) else 0, (time.time() - t0) / 60)
    write_manifest(out_dir, log)


if __name__ == "__main__":
    main()
