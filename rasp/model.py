"""
RASP v2: corrected Python implementation of the Rainwater Analysis and
Simulation Program mass balance.

The tank water balance follows the order of operations in the original RASP
(Rain.m, 2017) so that results remain comparable with Alamdari et al. (2018),
with the defects documented in docs/RASP_port_notes.md removed:

  * indoor demand is spread over exactly the hours supplied (fixes D1);
  * yield is always limited to the water stored above the reserve (fixes D2);
  * every supplied time step is simulated and counted (fixes D3);
  * overflow is assigned to the step in which the inflow occurs (fixes D4);
  * the dewatering branch is not carried over (D5); a controlled-release
    option will be added separately if forecast-based release is studied.

The model is time-step agnostic: pass hourly or daily series. All volumes are
in cubic metres and all depths in millimetres.

Operating rules (``rule`` argument)
-----------------------------------
For storage S (start of step), inflow Q, demand D, capacity C and reserve
R = reserve_frac * C:

  "rasp"  Original RASP order. Y = min(D, max(S - R, 0)); S' = S - Y + Q;
          spill = max(S' - C, 0); S = min(S', C).
  "yas"   Yield after spillage (Fewkes and Butler, 2000).
          Y = min(D, max(S - R, 0)); spill = max(S + Q - C, 0);
          S = min(S + Q, C) - Y.
  "ybs"   Yield before spillage. Y = min(D, max(S + Q - R, 0));
          S' = S + Q - Y; spill = max(S' - C, 0); S = min(S', C).

"rasp" and "yas" differ only in the volume that overflows: under "yas" the
tank is assumed to fill to capacity before the step's withdrawal, so more
water spills. "ybs" lets the step's inflow meet the step's demand. The three
rules converge as the time step shortens; their spread at a daily step is a
model-structure uncertainty that the study reports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

RULES = {"rasp": 0, "yas": 1, "ybs": 2}


# --------------------------------------------------------------------------
# Core single-tank simulation
# --------------------------------------------------------------------------
@njit(cache=True)
def _step(S, Q, D, C, R, rule):
    if rule == 2:  # ybs
        avail = S + Q - R
        Y = D if D < avail else (avail if avail > 0.0 else 0.0)
        Sp = S + Q - Y
        spill = Sp - C if Sp > C else 0.0
        Sn = Sp if Sp < C else C
    else:
        avail = S - R
        Y = D if D < avail else (avail if avail > 0.0 else 0.0)
        if rule == 0:  # rasp
            Sp = S - Y + Q
            spill = Sp - C if Sp > C else 0.0
            Sn = Sp if Sp < C else C
        else:  # yas: fill to capacity first, then withdraw
            Sp = S + Q
            spill = Sp - C if Sp > C else 0.0
            Sn = (Sp if Sp < C else C) - Y
    return Y, spill, Sn


@njit(cache=True)
def simulate_series(inflow, demand, capacity, reserve_frac, init_frac, rule):
    """Return per-step yield, spill and end-of-step storage (m3)."""
    n = inflow.shape[0]
    Y = np.empty(n)
    U = np.empty(n)
    S = np.empty(n)
    C = capacity
    R = reserve_frac * C
    s = init_frac * C
    for t in range(n):
        y, u, s = _step(s, inflow[t], demand[t], C, R, rule)
        Y[t] = y
        U[t] = u
        S[t] = s
    return Y, U, S


@njit(cache=True)
def _simulate_totals(inflow, demand, C, R, s0, rule, spill_threshold):
    """Totals and counts without storing the series (for large batches)."""
    sy = 0.0
    su = 0.0
    sq = 0.0
    sd = 0.0
    n_def = 0
    n_dem = 0
    n_spill = 0
    s = s0
    for t in range(inflow.shape[0]):
        q = inflow[t]
        d = demand[t]
        y, u, s = _step(s, q, d, C, R, rule)
        sy += y
        su += u
        sq += q
        sd += d
        if d > 0.0:
            n_dem += 1
            if d - y > 1e-12:
                n_def += 1
        if u > spill_threshold:
            n_spill += 1
    return sy, su, sq, sd, n_def, n_dem, n_spill, s


@njit(parallel=True, cache=True)
def simulate_batch(rain_mm, roof_area, runoff_coef, initial_loss_mm, capacity,
                   demand_profiles, profile_index, reserve_frac, init_frac,
                   rule, spill_threshold):
    """Simulate many tank configurations on one rainfall series.

    rain_mm          (T,) rainfall depth per step, mm
    roof_area        (K,) roof (horizontal projected) area, m2
    runoff_coef      (K,) volumetric runoff coefficient, -
    initial_loss_mm  (K,) per-step depression/first-flush loss, mm
    capacity         (K,) tank capacity, m3
    demand_profiles  (P, T) demand per step, m3
    profile_index    (K,) which demand profile each configuration uses
    Returns an array (K, 8): yield, spill, inflow, demand, deficit steps,
    demand steps, spill steps, final storage.
    """
    K = roof_area.shape[0]
    T = rain_mm.shape[0]
    out = np.empty((K, 8))
    for k in prange(K):
        inflow = np.empty(T)
        f = runoff_coef[k] * roof_area[k] / 1000.0
        il = initial_loss_mm[k]
        for t in range(T):
            p = rain_mm[t] - il
            inflow[t] = f * p if p > 0.0 else 0.0
        C = capacity[k]
        sy, su, sq, sd, n_def, n_dem, n_spill, s_end = _simulate_totals(
            inflow, demand_profiles[profile_index[k]], C, reserve_frac * C,
            init_frac * C, rule, spill_threshold)
        out[k, 0] = sy
        out[k, 1] = su
        out[k, 2] = sq
        out[k, 3] = sd
        out[k, 4] = n_def
        out[k, 5] = n_dem
        out[k, 6] = n_spill
        out[k, 7] = s_end
    return out


# --------------------------------------------------------------------------
# Convenience wrapper
# --------------------------------------------------------------------------
@dataclass
class TankResult:
    yield_m3: np.ndarray
    spill_m3: np.ndarray
    storage_m3: np.ndarray
    inflow_m3: np.ndarray
    demand_m3: np.ndarray
    initial_storage_m3: float

    @property
    def water_supply_reliability(self) -> float:
        """lambda_WS: fraction of demand volume met (sum Y / sum D)."""
        d = self.demand_m3.sum()
        return float(self.yield_m3.sum() / d) if d > 0 else float("nan")

    @property
    def runoff_capture_reliability(self) -> float:
        """lambda_RC: 1 - sum(spill) / sum(roof runoff)."""
        q = self.inflow_m3.sum()
        return float(1.0 - self.spill_m3.sum() / q) if q > 0 else float("nan")

    @property
    def time_reliability(self) -> float:
        """Fraction of steps with positive demand in which demand was fully met."""
        m = self.demand_m3 > 0
        if not m.any():
            return float("nan")
        return float(np.mean(self.demand_m3[m] - self.yield_m3[m] <= 1e-12))

    @property
    def mass_balance_error_m3(self) -> float:
        return float(self.initial_storage_m3 + self.inflow_m3.sum()
                     - self.yield_m3.sum() - self.spill_m3.sum()
                     - self.storage_m3[-1])


def roof_inflow(rain_mm, roof_area_m2, runoff_coef=0.9, initial_loss_mm=0.0):
    """Roof runoff volume per step (m3). The default coefficient of 0.9 and zero
    loss match RASP (2018); initial_loss_mm is applied to every step."""
    p = np.maximum(np.asarray(rain_mm, float) - initial_loss_mm, 0.0)
    return runoff_coef * p * roof_area_m2 / 1000.0


def run_tank(rain_mm, demand_m3, roof_area_m2, capacity_m3, runoff_coef=0.9,
             reserve_frac=0.10, init_frac=0.5, rule="rasp",
             initial_loss_mm=0.0) -> TankResult:
    """Simulate one tank and return series plus reliability metrics."""
    q = roof_inflow(rain_mm, roof_area_m2, runoff_coef, initial_loss_mm)
    d = np.ascontiguousarray(demand_m3, dtype=float)
    if d.shape != q.shape:
        raise ValueError("rain and demand series must have the same length")
    if capacity_m3 <= 0:
        raise ValueError("capacity must be positive")
    Y, U, S = simulate_series(q, d, float(capacity_m3), float(reserve_frac),
                              float(init_frac), RULES[rule])
    return TankResult(Y, U, S, q, d, init_frac * capacity_m3)


# --------------------------------------------------------------------------
# Demand builders
# --------------------------------------------------------------------------
LITRES_PER_FLUSH_2018 = 5.678117676  # 1.5 US gallons
FLUSHES_PER_PERSON_DAY_2018 = 4.0


def indoor_demand_hourly(n_days, persons, litres_per_person_day,
                         hours=range(9, 19)):
    """Hourly indoor nonpotable demand (m3). ``hours`` are hour-ending indices
    1..24 as in RASP (index h covers clock time h-1 to h), so the default
    range(9, 19) is 08:00-18:00. The daily volume is spread evenly over
    exactly len(hours) hours."""
    hours = list(hours)
    daily = persons * litres_per_person_day / 1000.0
    d = np.zeros((n_days, 24))
    for h in hours:
        d[:, h - 1] = daily / len(hours)
    return d.ravel()


def irrigation_rasp2018_hourly(dates, area_m2, weekly_depth_cm=2.54,
                               hour=16, months=range(4, 10)):
    """Irrigation schedule used in RASP (2018): half the weekly depth on two
    days per week, April-September, applied in one hour. The weekday pattern
    follows Rain.m: days whose (record index + 4) mod 7 is 2 or 5, counting the
    first day of the record as index 1."""
    dates = np.asarray(dates, dtype="datetime64[D]")
    n = dates.size
    idx = np.arange(1, n + 1)
    on = np.isin((idx + 4) % 7, (2, 5))
    month = (dates.astype("datetime64[M]").astype(int) % 12) + 1
    on &= np.isin(month, list(months))
    d = np.zeros((n, 24))
    d[on, hour - 1] = area_m2 * (weekly_depth_cm / 2.0) / 100.0
    return d.ravel()


def rasp2018_demand_hourly(dates, irrigated_area_m2, persons,
                           legacy_indoor_hours=False):
    """Demand used in Alamdari et al. (2018): 22.7 L/person/day for toilet
    flushing between 08:00 and 18:00 plus the irrigation schedule above.

    With ``legacy_indoor_hours=True`` the indoor rate is reproduced exactly as
    Rain.m applied it (daily volume / 10 over 11 hours, i.e. 10 % more water);
    use this only for regression tests against the original program."""
    n = len(dates)
    lpcd = LITRES_PER_FLUSH_2018 * FLUSHES_PER_PERSON_DAY_2018
    if legacy_indoor_hours:
        indoor = indoor_demand_hourly(n, persons, lpcd * 11.0 / 10.0,
                                      hours=range(8, 19))
    else:
        indoor = indoor_demand_hourly(n, persons, lpcd, hours=range(9, 19))
    return indoor + irrigation_rasp2018_hourly(dates, irrigated_area_m2)


HUNDREDTH_INCH_MM = 0.254


# --------------------------------------------------------------------------
# National runs: annual totals for many designs on one daily series
# --------------------------------------------------------------------------
@njit(cache=True)
def soil_irrigation_mm(rain_mm, et0_mm, season, kc, soil_cap_mm, efficiency):
    """Daily landscape irrigation requirement (mm of irrigated area per day).

    A single-bucket root-zone water balance in the spirit of FAO-56: rain
    fills the bucket up to soil_cap_mm (excess drains), crop water use is
    kc * ET0, and on growing-season days any shortfall is supplied by
    irrigation, applied with the given efficiency. Outside the season no
    irrigation is applied and the bucket simply dries. Gap days (NaN rain)
    produce no irrigation and leave the bucket unchanged."""
    n = rain_mm.shape[0]
    out = np.zeros(n)
    sw = soil_cap_mm
    for t in range(n):
        p = rain_mm[t]
        if p != p:  # NaN: missing day
            continue
        sw = min(soil_cap_mm, sw + p)
        etc = kc * et0_mm[t]
        if sw >= etc:
            sw -= etc
        else:
            deficit = etc - sw
            sw = 0.0
            if season[t]:
                out[t] = deficit / efficiency
                # irrigation refills the used water only (no extra storage)
    return out


def annual_batch(rain_mm, year_idx, n_years, big_mm, irr_mm,
                 roof_area, coef, loss_mm, capacity, indoor_m3, irr_area,
                 reserve_frac, init_frac, rule, spinup_days):
    """As annual_batch_flag, with large-storm steps defined as rain >= big_mm."""
    with np.errstate(invalid="ignore"):
        flag = np.asarray(rain_mm) >= big_mm
    prof = np.ones(np.asarray(rain_mm).shape[0])
    return annual_batch_flag(rain_mm, flag, year_idx, n_years, irr_mm, prof, roof_area,
                             coef, loss_mm, capacity, indoor_m3, irr_area,
                             reserve_frac, init_frac, rule, spinup_days)


@njit(parallel=True, cache=True)
def annual_batch_flag(rain_mm, big_flag, year_idx, n_years, irr_mm, indoor_profile,
                      roof_area, coef, loss_mm, capacity, indoor_m3, irr_area,
                      reserve_frac, init_frac, rule, spinup_days):
    """Simulate K designs on one daily (or hourly) series and return annual
    totals, shape (K, n_years, 7):
      0 yield, 1 demand, 2 spill, 3 roof inflow (m3),
      4 inflow and 5 spill on 'large-storm' steps (big_flag true; for an
        hourly series the flag can mark every hour of a large-storm day),
      6 number of missing (NaN) steps in the year.
    Demand of design k on step t =
        indoor_m3[k] * indoor_profile[t] + irr_area[k] * irr_mm[t] / 1000,
    so indoor_m3 is the demand per step of a uniform profile (indoor_profile
    = 1); an hourly profile that averages 1 over the day keeps the daily total.
    Missing steps carry storage unchanged and add nothing to any total.
    The first spinup_days are simulated once to set the initial storage, then
    the full series is simulated from that state."""
    K = roof_area.shape[0]
    T = rain_mm.shape[0]
    out = np.zeros((K, n_years, 7))
    for k in prange(K):
        C = capacity[k]
        R = reserve_frac * C
        f = coef[k] * roof_area[k] / 1000.0
        s = init_frac * C
        for t in range(min(spinup_days, T)):
            p = rain_mm[t]
            if p != p:
                continue
            q = f * (p - loss_mm[k]) if p > loss_mm[k] else 0.0
            d = indoor_m3[k] * indoor_profile[t] + irr_area[k] * irr_mm[t] / 1000.0
            y, u, s = _step(s, q, d, C, R, rule)
        for t in range(T):
            yi = year_idx[t]
            p = rain_mm[t]
            if p != p:
                out[k, yi, 6] += 1.0
                continue
            q = f * (p - loss_mm[k]) if p > loss_mm[k] else 0.0
            d = indoor_m3[k] * indoor_profile[t] + irr_area[k] * irr_mm[t] / 1000.0
            y, u, s = _step(s, q, d, C, R, rule)
            out[k, yi, 0] += y
            out[k, yi, 1] += d
            out[k, yi, 2] += u
            out[k, yi, 3] += q
            if big_flag[t]:
                out[k, yi, 4] += q
                out[k, yi, 5] += u
    return out
