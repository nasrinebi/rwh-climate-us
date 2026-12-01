"""Supplementary verification of the Python RASP (figure and table).

Panel A-B: Python translation of Rain.m versus the original MATLAB code run in
GNU Octave, for all reference cases (synthetic rainfall records).
Panel C-D: effect of correcting defects D1-D4 (RASP v2 minus the original) on
lambda_WS and lambda_RC across the same cases.

All inputs are synthetic hourly rainfall records generated in
make_reference.py; these results verify the code, they are not findings about
any U.S. city.

    python tests/verify_port_figure.py   ->  docs/figures/FigS_RASP_verification.(svg|pdf|png)
                                             docs/RASP_defect_effects.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rasp import figstyle, legacy, model  # noqa: E402

REF = ROOT / "tests" / "reference"
CLIM = ["humid", "semiarid", "convective"]
OUT = ROOT / "docs" / "figures"


def main():
    cases = pd.read_csv(REF / "cases.csv", index_col=0)
    oc = pd.read_csv(REF / "octave_outputs.csv", index_col=0)
    data = {i: (np.loadtxt(REF / f"prcp_{n}.csv", delimiter=","),
                np.loadtxt(REF / f"month_{n}.csv").astype(int)) for i, n in enumerate(CLIM)}
    rows = []
    for cid, a in cases.iterrows():
        p, m = data[int(a.climate)]
        lg = legacy.rain(a.AP, m, p, a.VolTank, a.VolTankInit, a.IrArea, a.IrDemand,
                         a.RoofA, a.Co, a.ipe, a.Reserve, a.Dewater, a.DWTime,
                         int(a.IrHour), int(a.NPBegin), int(a.NPEnd))
        o = oc.loc[cid]
        row = dict(case=cid, climate=CLIM[int(a.climate)], V=a.VolTank, roof=a.RoofA,
                   irr=a.IrArea, pop=a.ipe, dewater=a.Dewater,
                   ws_oct=o.sigmaY / o.sigmaD if o.sigmaD > 0 else np.nan,
                   rc_oct=1 - o.sigmaU / o.sigmaQ,
                   ws_py=lg["Wsupply"], rc_py=lg["Wcapture"])
        if a.Dewater == 1:
            dates = pd.date_range("1981-01-01", periods=p.shape[0], freq="D")
            dem = model.rasp2018_demand_hourly(dates, a.IrArea, a.ipe)
            r = model.run_tank(p.ravel() * model.HUNDREDTH_INCH_MM, dem, a.RoofA,
                               a.VolTank, runoff_coef=a.Co, reserve_frac=a.Reserve,
                               init_frac=0.5, rule="rasp")
            row.update(ws_v2=r.water_supply_reliability,
                       rc_v2=r.runoff_capture_reliability,
                       mass_err_v2=r.mass_balance_error_m3)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["d_ws"] = df.ws_v2 - df.ws_py
    df["d_rc"] = df.rc_v2 - df.rc_py
    (ROOT / "docs").mkdir(exist_ok=True)
    df.to_csv(ROOT / "docs" / "RASP_defect_effects.csv", index=False)

    figstyle.use()
    fig, ax = plt.subplots(1, 4, figsize=(23.6, 6.4))
    for k, (key, lab) in enumerate([("ws", r"$\lambda_{WS}$"), ("rc", r"$\lambda_{RC}$")]):
        a_ = ax[k]
        x, y = df[f"{key}_oct"], df[f"{key}_py"]
        ok = x.notna()
        a_.scatter(x[ok], y[ok], s=40, c=figstyle.STEEL, edgecolors="black",
                   linewidths=0.3, zorder=3)
        figstyle.one_to_one(a_, 0, 1.0)
        a_.set_xlabel(f"Original MATLAB {lab}")
        a_.set_ylabel(f"Python translation {lab}")
        a_.set_title(f"{lab}: port vs original")
        md = float(np.nanmax(np.abs(x - y)))
        figstyle.stat_box(a_, f"max |difference| {md:.1e}\n(n = {int(ok.sum())})")
    d1 = df[df.dewater == 1]
    order = ["humid", "semiarid", "convective"]
    for k, (key, lab) in enumerate([("d_ws", r"$\lambda_{WS}$"), ("d_rc", r"$\lambda_{RC}$")]):
        a_ = ax[2 + k]
        vals = [d1.loc[d1.climate == c, key].dropna().to_numpy() for c in order]
        bp = a_.boxplot(vals, tick_labels=[c.capitalize() for c in order], widths=0.55,
                        patch_artist=True, medianprops=dict(color="black", lw=1.5),
                        flierprops=dict(marker="o", markerfacecolor=figstyle.SLATE,
                                        markersize=5, markeredgewidth=0.3))
        for b, col in zip(bp["boxes"], [figstyle.NAVY, figstyle.STEEL, figstyle.SLATE]):
            b.set_facecolor(col)
        a_.axhline(0, color="black", lw=0.8)
        a_.set_ylabel(f"Change in {lab} (v2 − original)")
        a_.set_title(f"Effect of correcting D1–D4 on {lab}")
        figstyle.stat_box(a_, f"median {np.nanmedian(d1[key]):+.3f}\n"
                              f"range {np.nanmin(d1[key]):+.3f} to {np.nanmax(d1[key]):+.3f}\n"
                              f"(n = {d1[key].notna().sum()})",
                        loc=(0.03, 0.97) if key == "d_ws" else (0.03, 0.30))
    figstyle.panel_letters(ax)
    fig.tight_layout(w_pad=3)
    OUT.mkdir(parents=True, exist_ok=True)
    figstyle.save(fig, OUT / "FigS_RASP_verification")

    s = d1.groupby("climate")[["d_ws", "d_rc"]].describe().T
    print(s.round(4).to_string())
    print("max |mass balance error| v2 (m3):", float(np.nanmax(np.abs(d1.mass_err_v2))))
    sel = d1[(d1.roof == 1000) & (d1.irr == 1000) & (((d1.V == 10) & (d1["pop"] == 0)) |
                                                     ((d1.V == 20) & (d1["pop"] == 80)))]
    print(sel[["climate", "V", "pop", "ws_py", "ws_v2", "rc_py", "rc_v2"]].round(4).to_string())


if __name__ == "__main__":
    main()
