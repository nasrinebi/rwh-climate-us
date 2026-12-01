"""Step 1b. Measure what the large climate extractions will actually cost from
this computer: compressed size of the zarr chunks that must be read, and the
download speed achieved with parallel requests. Prints a table of extraction
options with the volume (GB) and time (hours) each one needs.

Why this matters: LOCA2 is chunked (1 member, 468 days, 158 lat, 118 lon) and
CONUS404 (144 h, 175 y, 175 x). Extracting city points therefore reads whole
spatial tiles, i.e. most of the national field for every member and variable.

    python scripts\\s01b_measure_transfer.py
Takes 5 to 15 minutes and downloads about 1 to 2 GB of sample chunks (not kept).
If study_points.parquet exists (step 6), the tiles actually needed are counted;
otherwise typical counts are assumed (LOCA2 21 of 24 tiles, CONUS404 35 of 48).
"""
from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import s3fs

from common import get_logger, load_config, paths

cfg = load_config()
log = get_logger("s01b_measure_transfer", cfg)
P = paths(cfg)
random.seed(cfg["study"]["random_seed"])


def store_fs(endpoint):
    return s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": endpoint})


def zarray(fs, root, var):
    return json.loads(fs.cat(f"{root.rstrip('/')}/{var}/.zarray"))


def chunk_key(root, var, idx, sep):
    return f"{root.rstrip('/')}/{var}/" + sep.join(str(i) for i in idx)


def sample_sizes(fs, root, var, n, allowed=None):
    """Compressed sizes (bytes) of n random chunks; missing chunks count as 0.
    allowed maps a dimension number to the chunk indices that may be drawn
    (used to sample land tiles that contain cities, not ocean tiles)."""
    za = zarray(fs, root, var)
    sep = za.get("dimension_separator", ".")
    grid = [math.ceil(s / c) for s, c in zip(za["shape"], za["chunks"])]
    sizes, keys = [], []
    for _ in range(n):
        idx = [random.randrange(g) for g in grid]
        for d, choices in (allowed or {}).items():
            idx[d] = random.choice(list(choices))
        k = chunk_key(root, var, idx, sep)
        try:
            sizes.append(fs.size(k))
            keys.append(k)
        except FileNotFoundError:
            sizes.append(0)
    raw = np.prod(za["chunks"]) * np.dtype(za["dtype"]).itemsize
    return np.array(sizes), keys, za, raw, grid


def throughput(fs, keys, workers=8):
    keys = keys[: 4 * workers]
    t = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        nbytes = sum(len(b) for b in ex.map(fs.cat, keys))
    dt = time.perf_counter() - t
    return nbytes / dt / 1e6, nbytes / 1e6, dt


def tiles_needed(points, lat_axis, lon_axis, chunk_lat, chunk_lon, lon360=False):
    lon = np.mod(points.lon.to_numpy(), 360) if lon360 else points.lon.to_numpy()
    i = np.abs(lat_axis[None, :] - points.lat.to_numpy()[:, None]).argmin(1) // chunk_lat
    j = np.abs(lon_axis[None, :] - lon[:, None]).argmin(1) // chunk_lon
    return len(set(zip(i, j)))


def main():
    fs = store_fs(cfg["osn_endpoint"])
    pts_file = P["processed"] / "study_points.parquet"
    pts = pd.read_parquet(pts_file) if pts_file.exists() else None
    rows = []

    # ---------------- LOCA2 ----------------
    lres = {}
    for per, root in (("historical", cfg["loca2"]["store_historical"]),
                      ("future", cfg["loca2"]["store_future"])):
        root = root.replace("s3://", "")
        for var in cfg["loca2"]["variables"]:
            # land tiles in the central latitude band (lat tile 1, lon tiles 1-6)
            s, keys, za, raw, grid = sample_sizes(fs, root, var, 60,
                                                  {2: [1], 3: range(1, 7)})
            nz = s[s > 0]
            lres[(per, var)] = dict(mean_MB=float(nz.mean() / 1e6) if nz.size else 0,
                                    raw_MB=raw / 1e6, ratio=float(raw / nz.mean()) if nz.size else 0,
                                    missing=float((s == 0).mean()), grid=grid, keys=keys)
            log.info("LOCA2 %-10s %-6s chunk %.1f MB raw, %.1f MB compressed (ratio %.1f), "
                     "%.0f%% of sampled chunks absent", per, var, raw / 1e6,
                     lres[(per, var)]["mean_MB"], lres[(per, var)]["ratio"],
                     100 * lres[(per, var)]["missing"])
    if pts is not None:
        lat = 23.90625 + 0.0625 * np.arange(474)
        lon = 234.53125 + 0.0625 * np.arange(944)
        n_tiles = tiles_needed(pts, lat, lon, 158, 118, lon360=True)
    else:
        n_tiles = 21
    log.info("LOCA2 spatial tiles needed: %d of 24", n_tiles)

    # ---------------- CONUS404 ----------------
    c_root = cfg["conus404"]["store_historical"].replace("s3://", "")
    s, ckeys, za, raw, grid = sample_sizes(fs, c_root, cfg["conus404"]["precip_variable"],
                                           80, {1: range(1, 5), 2: range(1, 7)})
    nz = s[s > 0]
    c_mean = float(nz.mean() / 1e6)
    log.info("CONUS404 PREC_ACC_NC chunk %.1f MB raw, %.2f MB compressed (ratio %.1f)",
             raw / 1e6, c_mean, raw / nz.mean())

    # ---------------- speed ----------------
    mbps, mb, dt = throughput(fs, lres[("future", "pr")]["keys"])
    log.info("download speed: %.1f MB/s (%.0f MB in %.0f s, 8 parallel requests)", mbps, mb, dt)

    # ---------------- options ----------------
    def loca2_gb(n_hist, n_fut, vars_, hist_years=65):
        tot = 0.0
        for v in vars_:
            t_hist = math.ceil(hist_years * 365.25 / 468)
            tot += n_hist * n_tiles * t_hist * lres[("historical", v)]["mean_MB"]
            tot += n_fut * n_tiles * 68 * lres[("future", v)]["mean_MB"]
        return tot / 1e3

    opts = [
        ("LOCA2 pr, 10 models x 1 member, SSP2-4.5 + SSP5-8.5, 1981-2100", loca2_gb(10, 20, ["pr"], 34)),
        ("LOCA2 pr, 27 models x 1 member, SSP2-4.5 + SSP5-8.5, 1981-2100", loca2_gb(27, 54, ["pr"], 34)),
        ("LOCA2 pr, 27 models x 1 member, 3 SSPs, 1981-2100", loca2_gb(27, 81, ["pr"], 34)),
        ("LOCA2 pr+tasmax+tasmin, 27 models x 1 member, 3 SSPs, 1981-2100",
         loca2_gb(27, 81, ["pr", "tasmax", "tasmin"], 34)),
        ("LOCA2 pr, all members (108 hist, 221 future), 1950-2100", loca2_gb(108, 221, ["pr"], 65)),
        ("LOCA2 all variables, all members, 1950-2100",
         loca2_gb(108, 221, ["pr", "tasmax", "tasmin"], 65)),
    ]
    tchunks_30y = math.ceil(30 * 8766 / 144)
    for nt in (6, 10, 20, 35):
        opts.append((f"CONUS404 + PGW hourly, {nt} spatial tiles, 30 years",
                     2 * nt * tchunks_30y * c_mean / 1e3))
    for name, gb in opts:
        rows.append({"option": name, "GB": round(gb, 1),
                     "hours_at_measured_speed": round(gb * 1e3 / mbps / 3600, 1)})
    df = pd.DataFrame(rows)
    out = P["logs"] / "s01b_transfer_options.csv"
    df.to_csv(out, index=False)
    log.info("\n%s", df.to_string(index=False))
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
