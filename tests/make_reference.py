"""
Generate synthetic hourly rainfall records and run the ORIGINAL Rain.m in GNU
Octave to create reference outputs for the Python port.

This script is run once by the developer (it needs GNU Octave on the PATH and
the two MATLAB files of the original program, downloaded from
github.com/RainwaterHarvesting/Rainwater-Analysis-and-Simulation-Program
into tests/matlab_original/).
The resulting CSV files in tests/reference/ are shipped with the code, so
users do not need Octave to run the regression tests.

Usage (Linux/macOS with Octave installed):
    python tests/make_reference.py
"""
from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
MATLAB_DIR = HERE / "matlab_original"


def synthetic_record(seed: int, years: int, mean_gap_h: float, mean_dur_h: float,
                     mean_int_hundredths: float, start="1981-01-01"):
    """Alternating renewal rainfall: exponential dry gaps, geometric storm
    durations, gamma hourly depths rounded to 0.01 in (as in NCDC records)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=int(365.25 * years), freq="D")
    nh = len(dates) * 24
    p = np.zeros(nh)
    t = 0
    while t < nh:
        t += int(rng.exponential(mean_gap_h)) + 1
        dur = rng.geometric(1.0 / mean_dur_h)
        depth = rng.gamma(0.7, mean_int_hundredths / 0.7, size=dur)
        seg = np.round(depth)
        end = min(t + dur, nh)
        p[t:end] = seg[: end - t]
        t = end
    return dates, p.reshape(len(dates), 24)


CLIMATES = {
    # name: (seed, years, mean gap h, mean duration h, mean intensity [0.01 in/h])
    "humid": (11, 4, 70, 7, 6.0),
    "semiarid": (12, 4, 200, 4, 5.0),
    "convective": (13, 4, 90, 3, 14.0),
}

GRID = dict(
    VolTank=[1, 5, 10, 20, 40],
    RoofA=[100, 1000],
    IrArea=[0, 500, 1000],
    ipe=[0, 20, 80],
)
EXTRA_DEWATER = [0.5, 0.8]  # exercise the Dewater < 1 branch on a subset


def main():
    REF.mkdir(parents=True, exist_ok=True)
    cases = []
    for cname, (seed, yrs, gap, dur, inten) in CLIMATES.items():
        dates, prcp = synthetic_record(seed, yrs, gap, dur, inten)
        np.savetxt(REF / f"prcp_{cname}.csv", prcp, fmt="%d", delimiter=",")
        np.savetxt(REF / f"month_{cname}.csv", dates.month.values, fmt="%d")
        ap_in = prcp.sum() / 100.0 / (len(dates) / 365.25)
        for v, ra, ia, pe in itertools.product(*GRID.values()):
            cases.append((cname, ap_in, v, 0.5 * v, ia, 2.54, ra, 0.9, pe,
                          0.10, 1.0, 48, 16, 8, 18))
        for v, dw in itertools.product([5, 20], EXTRA_DEWATER):
            cases.append((cname, ap_in, v, 0.5 * v, 500, 2.54, 1000, 0.9, 20,
                          0.10, dw, 48, 16, 8, 18))
    cols = ["climate", "AP", "VolTank", "VolTankInit", "IrArea", "IrDemand",
            "RoofA", "Co", "ipe", "Reserve", "Dewater", "DWTime", "IrHour",
            "NPBegin", "NPEnd"]
    cdf = pd.DataFrame(cases, columns=cols)
    cdf.index.name = "case"
    cdf.to_csv(REF / "cases.csv")

    lines = [f"addpath('{MATLAB_DIR.as_posix()}');",
             f"C = csvread('{(REF / 'cases.csv').as_posix()}', 1, 0);",
             "names = {" + ",".join(f"'{c}'" for c in CLIMATES) + "};",
             f"fid = fopen('{(REF / 'octave_outputs.csv').as_posix()}', 'w');",
             "fprintf(fid, 'case,Pi3t,Pi4t,alpha,Pi1,Pi2,Pi3v,Pi4v,sigmaV,sigmaE,sigmaQ,sigmaD,sigmaO,sigmaI,sigmaU,sigmaM,sigmaS,sigmaY,d,N,s\\n');",
             "for ci = 1:numel(names)",
             f"  prcp = csvread(['{REF.as_posix()}/prcp_' names{{ci}} '.csv']);",
             f"  mon = csvread(['{REF.as_posix()}/month_' names{{ci}} '.csv']);",
             "  newdate = zeros(size(prcp,1), 6);",
             "  rows = find(C(:,2) == ci-1);",
             "  for q = rows'",
             "    a = C(q,:);",
             "    [o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,o14,o15,o16,o17,o18,o19,o20] = Rain(a(3),newdate,mon,prcp,a(4),a(5),a(6),a(7),a(8),a(9),a(10),a(11),a(12),a(13),a(14),a(15),a(16));",
             "    fprintf(fid, '%d', a(1));",
             "    fprintf(fid, ',%.17g', [o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,o14,o15,o16,o17,o18,o19,o20]);",
             "    fprintf(fid, '\\n');",
             "  end",
             "end",
             "fclose(fid);"]
    # csvread needs numeric columns: replace climate names with integer codes
    num = cdf.copy()
    num["climate"] = num["climate"].map({c: i for i, c in enumerate(CLIMATES)})
    num.to_csv(REF / "cases.csv")
    script = REF / "_run_original.m"
    script.write_text("\n".join(lines))
    subprocess.run(["octave", "--no-gui", "--quiet", str(script)], check=True)
    script.unlink()
    print("reference cases:", len(cdf))


if __name__ == "__main__":
    main()
