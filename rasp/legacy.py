"""
Line-by-line Python translation of the original RASP MATLAB function Rain.m
(Alamdari, Sample et al.; github.com/RainwaterHarvesting/
Rainwater-Analysis-and-Simulation-Program, commit 2ae3e00, June 2017).

Purpose
-------
This module exists only as a regression reference. It reproduces the MATLAB
code exactly, including its known defects, so that the corrected model in
``rasp.model`` can be compared against the program used in Alamdari et al.
(2018). Do not use it for new analyses.

Known defects reproduced here (documented in docs/RASP_port_notes.md):
  D1  Indoor nonpotable demand is divided over (NPEnd - NPBegin) hours but
      applied over NPBegin..NPEnd inclusive, so the daily indoor demand is
      (NPEnd - NPBegin + 1)/(NPEnd - NPBegin) times the stated value.
  D2  In an overflow hour, Outflow is set to the full demand without checking
      the reserve volume, so yield can exceed the water available above the
      reserve when the demand in that hour exceeds VolTank*(1 - Reserve).
  D3  The last (DWDay + 1) days of the record are not simulated, but the
      time-based metrics divide by the full record length.
  D4  Overflow caused by inflow in hour t is recorded in hour t + 1.
  D5  The dewatering branch (Dewater < 1) writes future InSpill values that
      later hours overwrite; the 2018 study used Dewater = 1 (disabled).

Units follow the MATLAB code: precipitation in hundredths of an inch per
hour, volumes in m3, irrigation demand in cm per week, areas in m2.

MATLAB is 1-based; this translation keeps 1-based loop counters and converts
to 0-based indices only when indexing arrays, to keep the correspondence with
Rain.m auditable.
"""
from __future__ import annotations

import numpy as np
from numba import njit

GPF = 5.678117676  # litres per flush (1.5 US gal)
FPD = 4.0          # flushes per person per day


@njit(cache=True)
def _rain_core(prcp, newmonth, VolTank, VolTankInit, IrArea, IrDemand, RoofA,
               Co, ipe, Reserve, Dewater, DWTime, IrHour, NPBegin, NPEnd):
    nd = prcp.shape[0]
    Runoff = np.zeros((nd, 24))
    CS = np.zeros((nd, 24))          # CisternStorage
    Spill = np.zeros((nd, 24))
    InSpill = np.zeros((nd, 24))
    Outflow = np.zeros((nd, 24))
    NPU = np.zeros((nd, 24))
    TD = np.zeros((nd, 24))          # TotalDemand
    IrD = np.zeros((nd, 24))
    Deficit = np.zeros((nd, 24))

    DWDay = int(np.floor(DWTime / 24.0))
    IND = FPD * GPF * ipe / 1000.0
    NP = IND / (NPEnd - NPBegin)
    CS[0, 0] = VolTankInit
    Vardewater = (VolTank - VolTank * Dewater) / DWTime
    VR = VolTank * Reserve
    VD = VolTank * Dewater

    nloop = nd - (DWDay + 1)
    for i in range(1, nloop + 1):           # MATLAB day index
        r = i - 1                            # 0-based row
        md = (i + 4) % 7
        if md == 2 or md == 5:
            irr = IrDemand / 2.0
        else:
            irr = 0.0
        mo = newmonth[r]
        if mo == 1 or mo == 2 or mo == 3 or mo == 10 or mo == 11 or mo == 12:
            mf = 0.0
        else:
            mf = 1.0
        IrD[r, IrHour - 1] = mf * (IrArea * irr / 100.0)
        for c in range(NPBegin, NPEnd + 1):
            NPU[r, c - 1] = NP

        for j in range(1, 24):              # MATLAB hour 1..23
            c = j - 1
            Runoff[r, c] = Co * prcp[r, c] * RoofA * 2.54 / 10000.0
            Runoff[r, 23] = Co * prcp[r, 23] * RoofA * 2.54 / 10000.0
            TD[r, c] = NPU[r, c] + IrD[r, c]
            TD[r, 23] = NPU[r, 23] + IrD[r, 23]
            CS[r, c + 1] = CS[r, c] + Runoff[r, c] - TD[r, c]
            CS[r + 1, 0] = CS[r, 23] + Runoff[r, 23] - TD[r, 23]

            DWDay1 = int(np.floor((DWTime - (24 - j)) / 24.0))
            DWDay2 = DWDay1

            # ---- hour j classification ----
            s = CS[r, c]
            d = TD[r, c]
            if s - d > VolTank or s > VolTank:
                Outflow[r, c] = d
                Spill[r, c] = s - VolTank
                InSpill[r, c] = 0.0
                CS[r, c] = VolTank
                Deficit[r, c] = 0.0
            elif s - d <= VolTank and s - d > VD and Runoff[r, c] != 0:
                Outflow[r, c] = d
                Spill[r, c] = 0.0
                InSpill[r, c] = 0.0
                Deficit[r, c] = 0.0
            elif s - d <= VolTank and s - d > VD and Runoff[r, c] == 0:
                Outflow[r, c] = d
                Spill[r, c] = 0.0
                InSpill[r, c] = Vardewater
                if DWTime > (24 - j) and DWDay1 >= 1 and Dewater < 1:
                    for k in range(1, 24 - j + 1):
                        InSpill[r, c + k] = Vardewater
                    for h in range(1, DWDay1 + 1):
                        InSpill[r + h, c] = Vardewater
                    for m in range(1, int(DWTime - (24 - j) - 24 * DWDay1) + 1):
                        if m > 24:
                            raise ValueError("column overflow (MATLAB array growth)")
                        InSpill[r + DWDay1 + 1, m - 1] = Vardewater
                if DWTime > (24 - j) and DWDay1 == 0 and Dewater < 1:
                    for k in range(1, 24 - j + 1):
                        InSpill[r, c + k] = Vardewater
                    for m in range(1, int(DWTime - (24 - j) - 24 * DWDay1) + 1):
                        if m > 24:
                            raise ValueError("column overflow (MATLAB array growth)")
                        InSpill[r + DWDay1 + 1, m - 1] = Vardewater
                if DWTime <= (24 - j) and Dewater < 1:
                    for k in range(1, int(DWTime) + 1):
                        InSpill[r, c + k] = Vardewater
                CS[r, c] = CS[r, c] - InSpill[r, c]
                Deficit[r, c] = 0.0
            elif s - d <= VD and s - d >= VR:
                Outflow[r, c] = d
                Spill[r, c] = 0.0
                InSpill[r, c] = 0.0
                Deficit[r, c] = 0.0
            elif s - d < VR and s > VR:
                Outflow[r, c] = s - VR
                Spill[r, c] = 0.0
                InSpill[r, c] = 0.0
                Deficit[r, c] = d - Outflow[r, c]
            elif s - d < VR and s <= VR:
                Outflow[r, c] = 0.0
                Spill[r, c] = 0.0
                InSpill[r, c] = 0.0
                Deficit[r, c] = d + VR - s
                CS[r, c] = VR
            CS[r, c + 1] = CS[r, c] + Runoff[r, c] - TD[r, c]

            # ---- hour 24 classification (repeated inside the j loop) ----
            s = CS[r, 23]
            d = TD[r, 23]
            if s - d > VolTank or s > VolTank:
                Outflow[r, 23] = d
                Spill[r, 23] = s - VolTank
                InSpill[r, 23] = 0.0
                CS[r, 23] = VolTank
                Deficit[r, 23] = 0.0
            elif s - d <= VolTank and s - d > VD and Runoff[r, 23] != 0:
                Outflow[r, 23] = d
                Spill[r, 23] = 0.0
                InSpill[r, 23] = 0.0
                Deficit[r, 23] = 0.0
            elif s - d <= VolTank and s - d > VD and Runoff[r, 23] == 0:
                Outflow[r, 23] = d
                Spill[r, 23] = 0.0
                InSpill[r, 23] = Vardewater
                if DWTime > 24 and Dewater < 1:
                    for h in range(1, DWDay2 + 1):
                        InSpill[r + h, 23] = Vardewater
                        InSpill[r + h, c] = Vardewater
                    for m in range(1, int(DWTime - 24 * DWDay2) + 1):
                        if m > 24:
                            raise ValueError("column overflow (MATLAB array growth)")
                        InSpill[r + DWDay2 + 1, m - 1] = Vardewater
                if DWTime <= 24 and Dewater < 1:
                    for k in range(1, int(DWTime) + 1):
                        InSpill[r + 1, k - 1] = Vardewater
                CS[r, 23] = CS[r, 23] - InSpill[r, 23]
                Deficit[r, 23] = 0.0
            elif s - d <= VD and s - d >= VR:
                Outflow[r, 23] = d
                Spill[r, 23] = 0.0
                InSpill[r, 23] = 0.0
                Deficit[r, 23] = 0.0
            elif s - d < VR and s > VR:
                Outflow[r, 23] = s - VR
                Spill[r, 23] = 0.0
                InSpill[r, 23] = 0.0
                Deficit[r, 23] = d - Outflow[r, 23]
            elif s - d < VR and s <= VR:
                Outflow[r, 23] = 0.0
                Spill[r, 23] = 0.0
                InSpill[r, 23] = 0.0
                Deficit[r, 23] = d + VR - s
                CS[r, 23] = VR
            CS[r + 1, 0] = CS[r, 23] + Runoff[r, 23] - TD[r, 23]

            # ---- trailing adjustments ----
            s = CS[r, c]
            d = TD[r, c]
            if s - d <= VolTank and s - d > VD and Runoff[r, c] == 0 and Spill[r, c] == 0:
                InSpill[r, c] = Vardewater
            s24 = CS[r, 23]
            d24 = TD[r, 23]
            if s24 - d24 <= VolTank and s24 - d24 > VD and Runoff[r, 23] == 0 and Spill[r, 23] == 0:
                InSpill[r, 23] = Vardewater
            if s - d <= VD and s - d > VR:
                CS[r, c + 1] = s - Outflow[r, c] + Runoff[r, c]
            if s - d < VR and s - d <= VR:
                CS[r, c + 1] = VR + Runoff[r, c]
            # MATLAB re-reads CisternStorage(i,24) here; when j = 23 it has
            # just been overwritten by the two statements above.
            s24 = CS[r, 23]
            if s24 - d24 > VolTank or s24 > VolTank:
                CS[r, 23] = VolTank

    return Runoff, CS, Spill, InSpill, Outflow, TD, Deficit


def rain(AP, newmonth, prcp, VolTank, VolTankInit, IrArea, IrDemand, RoofA, Co,
         ipe, Reserve, Dewater, DWTime, IrHour, NPBegin, NPEnd):
    """Python equivalent of ``Rain.m``; returns the same 20 outputs as a dict.

    ``prcp`` is an (ndays, 24) array in hundredths of an inch; ``newmonth`` is
    the calendar month (1-12) of each row; ``AP`` is the average annual
    rainfall in inches (used only to normalise alpha and Pi2).
    """
    prcp = np.ascontiguousarray(prcp, dtype=np.float64)
    newmonth = np.ascontiguousarray(newmonth, dtype=np.int64)
    Runoff, CS, Spill, InSpill, Outflow, TD, Deficit = _rain_core(
        prcp, newmonth, float(VolTank), float(VolTankInit), float(IrArea),
        float(IrDemand), float(RoofA), float(Co), float(ipe), float(Reserve),
        float(Dewater), float(DWTime), int(IrHour), int(NPBegin), int(NPEnd))

    # MATLAB reshape(X',1,[]) flattens row by row, which is C order here.
    rainv = prcp.ravel() * 2.54
    runoff = Runoff.ravel()
    cs = CS.ravel()
    spill = Spill.ravel()
    inspill = InSpill.ravel()
    td = TD.ravel()
    deficit = Deficit.ravel()
    out = Outflow.ravel()
    imp = td - out
    supyield = np.minimum(td, cs)
    yld = np.minimum(out, cs)

    d = int(np.count_nonzero(deficit > 0))
    N = rainv.size
    s = int(np.count_nonzero(spill > 0))
    nhours = prcp.size
    res = dict(
        Pi3t=1 - d / N,
        Pi4t=1 - s / N,
        alpha=yld.sum() / (AP * (2.54 / 100) * RoofA * nhours / (365 * 24)),
        Pi1=VolTank / RoofA ** 1.5,
        Pi2=out.sum() / (RoofA * (AP * (2.54 / 100)) * nhours / (365 * 24)),
        Pi3v=yld.sum() / td.sum() if td.sum() != 0 else np.nan,
        Pi4v=1 - spill.sum() / runoff.sum(),
        sigmaV=cs.sum(), sigmaE=deficit.sum(), sigmaQ=runoff.sum(),
        sigmaD=td.sum(), sigmaO=out.sum(), sigmaI=inspill.sum(),
        sigmaU=spill.sum(), sigmaM=imp.sum(), sigmaS=supyield.sum(),
        sigmaY=yld.sum(), d=d, N=N, s=s,
    )
    # Wsupply and Wcapture as defined in the RASP driver script
    res["Wsupply"] = res["sigmaY"] / res["sigmaD"] if res["sigmaD"] != 0 else np.nan
    res["Wcapture"] = 1 - res["sigmaU"] / res["sigmaQ"]
    return res


OUTPUT_ORDER = ["Pi3t", "Pi4t", "alpha", "Pi1", "Pi2", "Pi3v", "Pi4v", "sigmaV",
                "sigmaE", "sigmaQ", "sigmaD", "sigmaO", "sigmaI", "sigmaU",
                "sigmaM", "sigmaS", "sigmaY", "d", "N", "s"]
