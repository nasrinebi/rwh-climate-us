"""Stage 3, step 20. Inventory of missing values in the extracted climate files.

For every LOCA2 and CONUS404 file, lists the sampling points and dates with
missing values, as contiguous gaps (start, end, length). Missing values in
the cloud copy of LOCA2 occur in whole zarr chunks (468 days x one spatial
tile), so gaps are reported per point as date ranges.

    python scripts\\s20_gap_inventory.py

Outputs:
  results\\qc\\climate_gaps.csv          one row per (file, point, gap)
  results\\qc\\climate_gap_summary.csv   one row per file
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import get_logger, load_config, paths

cfg = load_config()
log = get_logger("s20_gap_inventory", cfg)
P = paths(cfg)


def gaps_in(path: Path, var: str):
    rows = []
    with xr.open_dataset(path) as ds:
        v = ds[var].transpose("time", "point")
        miss = v.isnull().values
        times = pd.DatetimeIndex(v.time.values)
        pts = v.point.values.astype(str)
        cols = np.where(miss.any(axis=0))[0]
        for j in cols:
            m = miss[:, j].astype(np.int8)
            d = np.diff(np.concatenate([[0], m, [0]]))
            starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
            for s, e in zip(starts, ends):
                rows.append({"file": path.name, "point_id": pts[j],
                             "start": times[s], "end": times[e], "steps": int(e - s + 1)})
        summary = {"file": path.name, "steps": miss.shape[0], "points": miss.shape[1],
                   "points_with_gaps": len(cols),
                   "missing_fraction": float(miss.mean())}
    return rows, summary


def main():
    out_dir = P["results"] / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, summ = [], []
    sets = [(P["loca2"] / per / "pr", "pr") for per in ("historical", "future")]
    sets += [(P["conus404"] / w, cfg["conus404"]["precip_variable"]) for w in ("historical", "pgw")]
    for folder, var in sets:
        files = sorted(f for f in folder.glob("*.nc") if not f.name.endswith(".tmp.nc"))
        for f in files:
            r, s = gaps_in(f, var)
            s["dataset"] = f"{folder.parent.name}/{folder.name}"
            rows += r
            summ.append(s)
            if s["points_with_gaps"]:
                log.info("%-55s %4d points with gaps, missing %.4f", f.name,
                         s["points_with_gaps"], s["missing_fraction"])
        log.info("%s: %d files checked", folder, len(files))
    g = pd.DataFrame(rows, columns=["file", "point_id", "start", "end", "steps"])
    g.to_csv(out_dir / "climate_gaps.csv", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(out_dir / "climate_gap_summary.csv", index=False)
    if len(sm):
        log.info("files with any gap: %d of %d; total missing fraction %.5f",
                 int((sm.points_with_gaps > 0).sum()), len(sm),
                 float((sm.missing_fraction * sm.steps * sm.points).sum()
                       / (sm.steps * sm.points).sum()))
    if len(g):
        log.info("gap lengths (steps): %s", g.steps.value_counts().head(10).to_dict())


if __name__ == "__main__":
    main()
