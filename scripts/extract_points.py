"""Point extraction from cloud zarr stores (shared by steps 7-10).

Reads only the zarr chunks that contain the requested points, reports the
expected transfer volume before reading, and writes one netCDF file per
(variable, ensemble member) with dimensions (time, point).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree


def open_store(url: str, endpoint: str | None = None) -> xr.Dataset:
    """Open a consolidated zarr store on the USGS OSN pod (s3://... with an
    endpoint), on AWS (s3://... without endpoint) or on local disk."""
    if url.startswith("s3://"):
        so = {"anon": True}
        if endpoint:
            so["client_kwargs"] = {"endpoint_url": endpoint}
        return xr.open_zarr(url, storage_options=so, consolidated=True)
    return xr.open_zarr(url, consolidated=True)


def nearest_regular(axis: np.ndarray, values: np.ndarray, tol: float) -> np.ndarray:
    """Index of the nearest grid coordinate on a 1-D monotonic axis."""
    axis = np.asarray(axis, float)
    flip = axis[0] > axis[-1]
    a = axis[::-1] if flip else axis
    i = np.clip(np.searchsorted(a, values), 1, len(a) - 1)
    left, right = a[i - 1], a[i]
    i = np.where(np.abs(values - left) <= np.abs(values - right), i - 1, i)
    err = np.abs(a[i] - values)
    if np.any(err > tol):
        raise ValueError(f"{int((err > tol).sum())} points farther than {tol} "
                         "from any grid coordinate")
    return (len(a) - 1 - i) if flip else i


def nearest_curvilinear(lat2d, lon2d, lats, lons):
    """(iy, ix, distance_km) of the nearest cell on a curvilinear grid."""
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                                np.sin(la)])
    tree = cKDTree(xyz(np.ravel(lat2d), np.ravel(lon2d)))
    d, k = tree.query(xyz(np.asarray(lats), np.asarray(lons)))
    iy, ix = np.unravel_index(k, np.shape(lat2d))
    return iy, ix, d * 6371.0


def chunk_transfer_estimate(da: xr.DataArray, point_idx: dict,
                            other_idx: dict | None = None) -> dict:
    """Bytes that must be read to extract the points, given zarr chunking.

    point_idx maps each horizontal dimension to the integer indices of the
    points; other_idx maps any further selected dimension (e.g. ensemble) to
    the selected indices. All time steps are assumed to be read. Uncompressed
    chunk bytes are reported; the network transfer is usually several times
    smaller because zarr chunks are compressed."""
    other_idx = other_idx or {}
    chunks = da.encoding.get("chunks") or tuple(max(c) for c in da.chunks)
    csize = dict(zip(da.dims, chunks))
    n_space = len(set(zip(*[np.asarray(point_idx[d]) // csize[d]
                            for d in point_idx])))
    n = n_space
    for d in da.dims:
        if d in point_idx:
            continue
        if d in other_idx:
            n *= len(set(np.asarray(other_idx[d]) // csize[d]))
        else:
            n *= math.ceil(da.sizes[d] / csize[d])
    chunk_bytes = da.dtype.itemsize * float(np.prod(chunks))
    n_pts = len(next(iter(point_idx.values())))
    n_vals = n_pts * da.sizes.get("time", 1) * int(np.prod(
        [len(v) for v in other_idx.values()] or [1]))
    return {"chunks": {k: int(v) for k, v in csize.items()},
            "spatial_chunks_touched": int(n_space), "chunks_read": int(n),
            "uncompressed_GB": n * chunk_bytes / 1e9,
            "point_values_GB": n_vals * da.dtype.itemsize / 1e9}


def extract_to_netcdf(da: xr.DataArray, sel: dict, points: pd.DataFrame,
                      out: Path, time_block: int = 3650, attrs: dict | None = None):
    """Vectorised point selection, read in time blocks, written to netCDF.

    sel maps grid dimensions to integer index arrays (one per point)."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    idx = {d: xr.DataArray(np.asarray(v), dims="point") for d, v in sel.items()}
    nt = da.sizes["time"]
    parts = []
    for t0 in range(0, nt, time_block):
        blk = da.isel(time=slice(t0, min(nt, t0 + time_block))).isel(idx)
        parts.append(blk.load())
    res = xr.concat(parts, dim="time")
    res = res.assign_coords(point=("point", points["point_id"].to_numpy()))
    for c in ("UACE20", "lat", "lon"):
        if c in points:
            res = res.assign_coords({f"req_{c}": ("point", points[c].to_numpy())})
    ds = res.to_dataset(name=da.name or "value")
    ds.attrs.update(attrs or {})
    enc = {ds_var: {"zlib": True, "complevel": 4} for ds_var in ds.data_vars}
    tmp = out.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=enc)
    tmp.replace(out)
    return out


def check_netcdf(path: Path, var: str, n_points: int, n_time: int) -> dict:
    with xr.open_dataset(path) as ds:
        v = ds[var]
        ok_shape = v.sizes.get("point") == n_points and v.sizes.get("time") == n_time
        frac_nan = float(v.isnull().mean())
        return {"file": path.name, "shape_ok": bool(ok_shape),
                "nan_fraction": frac_nan, "min": float(v.min()),
                "max": float(v.max())}
