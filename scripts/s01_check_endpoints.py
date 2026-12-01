"""Step 1. Check that every data provider is reachable from this computer and
record the structure (dimensions, variables, chunking) of the cloud zarr stores.

Only metadata is read, so this takes a few minutes and downloads < 50 MB.
Failed checks are reported in logs\\s01_check_endpoints.log.

    python scripts\\s01_check_endpoints.py
"""
from __future__ import annotations

import json
import traceback

import requests
import xarray as xr

from common import USER_AGENT, get_logger, load_config, osn_storage_options, paths

cfg = load_config()
log = get_logger("s01_check_endpoints", cfg)
P = paths(cfg)
H = {"User-Agent": USER_AGENT}

HTTP_CHECKS = {
    "Census TIGER 2023 urban areas": "https://www2.census.gov/geo/tiger/TIGER2023/UAC/tl_2023_us_uac20.zip",
    "Census cartographic tracts 2022": "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_tract_500k.zip",
    "Census cartographic places 2022": "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_place_500k.zip",
    "Census ACS API": f"https://api.census.gov/data/{cfg['census']['acs_year']}/acs/acs5?get=NAME,B01003_001E&for=state:51",
    "CDC SVI 2022 REST layer": "https://onemap.cdc.gov/onemapservices/rest/services/SVI/CDC_ATSDR_Social_Vulnerability_Index_2022_USA/MapServer/2?f=json",
    "EPA CSO inventory": "https://echo.epa.gov/files/echodownloads/ALL_CSO_downloads.zip",
    "FEMA/ORNL USA Structures listing": "https://disasters.geoplatform.gov/USA_Structures/",
    "USGS ScienceBase water use": "https://www.sciencebase.gov/catalog/item/65f86970d34e97daac9ff4c8?format=json",
    "USGS GDP STAC LOCA2 (future)": cfg["loca2"]["stac_future"],
    "NOAA AORC bucket": cfg["aorc"]["bucket_url"] + "/?list-type=2&max-keys=3",
}

ZARR_CHECKS = {
    "LOCA2 historical daily": cfg["loca2"]["store_historical"],
    "LOCA2 future daily": cfg["loca2"]["store_future"],
    "CONUS404 hourly": cfg["conus404"]["store_historical"],
    "CONUS404 PGW hourly": cfg["conus404"]["store_pgw"],
    "gridMET daily": cfg["gridmet"]["store"],
}

summary = {}
for name, url in HTTP_CHECKS.items():
    try:
        r = requests.head(url, headers=H, timeout=60, allow_redirects=True)
        if r.status_code in (403, 405) or not r.ok:  # some servers refuse HEAD
            r = requests.get(url, headers=H, timeout=60, stream=True)
        size = r.headers.get("Content-Length", "?")
        log.info("HTTP %s  %-36s %s bytes  %s", r.status_code, name, size, url)
        summary[name] = r.status_code
        r.close()
    except Exception as e:  # noqa: BLE001
        log.error("FAILED %-36s %s  (%s)", name, url, e)
        summary[name] = str(e)

for name, store in ZARR_CHECKS.items():
    try:
        ds = xr.open_zarr(store, storage_options=osn_storage_options(cfg),
                          consolidated=True)
        log.info("ZARR OK  %s  %s", name, store)
        log.info("   dims: %s", dict(ds.sizes))
        for v in list(ds.data_vars)[:40]:
            da = ds[v]
            enc = da.encoding
            log.info("   var %-28s dims=%s dtype=%s chunks=%s units=%s", v,
                     da.dims, da.dtype, enc.get("chunks"), da.attrs.get("units"))
        if "time" in ds.coords:
            log.info("   time: %s to %s", str(ds.time.values[0])[:19],
                     str(ds.time.values[-1])[:19])
        if "ensemble" in ds.coords:
            log.info("   ensemble members: %d (first: %s)", ds.sizes["ensemble"],
                     list(ds.ensemble.values[:3]))
        for key in ("version", "title", "source", "history"):
            if key in ds.attrs:
                log.info("   attr %s: %s", key, str(ds.attrs[key])[:300])
        summary[name] = "ok"
    except Exception as e:  # noqa: BLE001
        log.error("ZARR FAILED %s %s\n%s", name, store, traceback.format_exc(limit=3))
        summary[name] = str(e)

out = P["logs"] / "s01_endpoint_summary.json"
out.write_text(json.dumps(summary, indent=1, default=str))
bad = [k for k, v in summary.items() if v not in ("ok", 200)]
log.info("%d checks, %d problems: %s", len(summary), len(bad), bad)
