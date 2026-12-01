"""Shared definitions for the Stage 3 simulations: calendars, demand inputs
and the set of building and tank designs simulated in every urban area.

A "design" is a building class, representative roof and demand case; each is
simulated at every storage depth in config_stage3.yml (capacity = depth x roof
area). Per urban area there are 30 designs:
  SF and MF: 3 roofs x (indoor only, indoor + irrigation at 0, 1.5, 3.0 C warming)
  NR:        3 roofs x (demand = 0.5 and 1.0 x mean baseline roof runoff)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_info(index) -> tuple[np.ndarray, np.ndarray]:
    """Calendar year and day of year on a 365-day scale (1..365) for a
    pandas DatetimeIndex or an xarray CFTimeIndex (noleap, 360_day, ...)."""
    if isinstance(index, pd.DatetimeIndex):
        year = index.year.to_numpy()
        d = index.dayofyear.to_numpy().copy()
        d[index.is_leap_year & (d >= 60)] -= 1
        return year, d
    year = np.array([t.year for t in index])
    d = np.array([t.dayofyr for t in index])
    if "360" in str(getattr(index, "calendar", "")):
        d = np.round((d - 0.5) * 365 / 360 + 0.5).astype(int)
    return year, np.clip(d, 1, 365)


def hargreaves_factor(tmean_c: np.ndarray, dT: float) -> np.ndarray:
    """Ratio of Hargreaves ET0 at T + dT to ET0 at T (temperature term only;
    the diurnal range and radiation terms are held at present values)."""
    return np.clip((tmean_c + dT + 17.8) / np.maximum(tmean_c + 17.8, 0.5), 0.0, None)


def climatology_by_point(clim: pd.DataFrame) -> dict:
    """point_id -> (et0[365], tmean[365]); urban-area mean as 'UA:<code>'."""
    out = {}
    for pid, g in clim.groupby("point_id"):
        g = g.sort_values("doy")
        out[pid] = (g.et0_mm.to_numpy(), g.tmean_c.to_numpy())
    for ua, g in clim.groupby("UACE20"):
        m = g.groupby("doy")[["et0_mm", "tmean_c"]].mean().sort_index()
        out[f"UA:{ua}"] = (m.et0_mm.to_numpy(), m.tmean_c.to_numpy())
    return out


def build_designs(ua: str, roof: pd.DataFrame, occ: pd.Series, S3: dict) -> pd.DataFrame:
    """Designs for one urban area (rows), without the storage dimension.

    roof : rows of roof_classes.parquet for this urban area
    occ  : the urban area's row of ua_occupancy.parquet
    """
    d = S3["demand"]
    lpcd = d["toilet_lpcd"] / 1000.0
    rows = []
    for cls in S3["buildings"]["classes"]:
        r = roof[roof.cls == cls]
        if r.empty:
            continue
        r = r.iloc[0]
        for k in (1, 2, 3):
            area = float(r[f"rep{k}_m2"])
            if cls == "SF":
                persons = float(occ.get("persons_per_SF", np.nan))
            elif cls == "MF":
                persons = float(occ.get("persons_per_m2_MF", np.nan)) * area
            else:
                persons = np.nan
            if cls in ("SF", "MF"):
                if not np.isfinite(persons) or persons <= 0:
                    continue
                for ratio in d["irrigated_to_roof_ratio"]:
                    warms = [0.0] if ratio == 0 else d["warming_steps_c"]
                    for w in warms:
                        tag = "indoor" if ratio == 0 else f"irr{ratio:g}_w{w:g}"
                        rows.append(dict(design=f"{cls}{k}_{tag}", cls=cls, rep=k, roof_m2=area,
                                         case=tag, persons=persons,
                                         indoor_m3=persons * lpcd,
                                         irr_area_m2=ratio * area, warm_c=float(w),
                                         nr_frac=np.nan))
            else:
                for f in d["nonresidential_demand_fraction"]:
                    rows.append(dict(design=f"{cls}{k}_nr{f:g}", cls=cls, rep=k, roof_m2=area,
                                     case=f"nr{f:g}", persons=np.nan, indoor_m3=np.nan,
                                     irr_area_m2=0.0, warm_c=0.0, nr_frac=float(f)))
    return pd.DataFrame(rows)


def design_names(S3: dict) -> list[str]:
    """Fixed list of design labels (same order in every urban area)."""
    d = S3["demand"]
    out = []
    for cls in S3["buildings"]["classes"]:
        for k in (1, 2, 3):
            if cls in ("SF", "MF"):
                for ratio in d["irrigated_to_roof_ratio"]:
                    warms = [0.0] if ratio == 0 else d["warming_steps_c"]
                    for w in warms:
                        out.append(f"{cls}{k}_" + ("indoor" if ratio == 0 else f"irr{ratio:g}_w{w:g}"))
            else:
                for f in d["nonresidential_demand_fraction"]:
                    out.append(f"{cls}{k}_nr{f:g}")
    return out


def expand(designs: pd.DataFrame, depths_mm: np.ndarray, S3: dict, pr_mean_mm_d: float):
    """Arrays for rasp.model.annual_batch at one point: one entry per
    (design, depth). Non-residential demand is nr_frac x the mean daily roof
    runoff of the 1981-2010 observed (gridMET) rainfall at the point."""
    t = S3["tank"]
    nd = len(depths_mm)
    roof = np.repeat(designs.roof_m2.to_numpy(float), nd)
    cap = roof * np.tile(depths_mm, len(designs)) / 1000.0
    ind = designs.indoor_m3.to_numpy(float).copy()
    nr = designs.nr_frac.notna().to_numpy()
    ind[nr] = (designs.nr_frac.to_numpy(float)[nr] * t["runoff_coef"]
               * designs.roof_m2.to_numpy(float)[nr] * pr_mean_mm_d / 1000.0)
    ind = np.repeat(ind, nd)
    ia = np.repeat(designs.irr_area_m2.to_numpy(float), nd)
    K = roof.size
    return dict(roof_area=roof, coef=np.full(K, float(t["runoff_coef"])),
                loss_mm=np.full(K, float(t["initial_loss_mm"])), capacity=cap,
                indoor_m3=ind, irr_area=ia)
