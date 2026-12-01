"""
Regression and conservation tests for the Python RASP.

Run from the code folder:   python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rasp import legacy, model  # noqa: E402

REF = ROOT / "tests" / "reference"
CLIMATES = ["humid", "semiarid", "convective"]


def _load_climate(name):
    p = np.loadtxt(REF / f"prcp_{name}.csv", delimiter=",")
    m = np.loadtxt(REF / f"month_{name}.csv").astype(int)
    return p, m


@pytest.fixture(scope="module")
def reference():
    cases = pd.read_csv(REF / "cases.csv", index_col=0)
    oc = pd.read_csv(REF / "octave_outputs.csv", index_col=0)
    data = {i: _load_climate(n) for i, n in enumerate(CLIMATES)}
    return cases, oc, data


def _legacy_run(a, data):
    p, m = data[int(a.climate)]
    return legacy.rain(a.AP, m, p, a.VolTank, a.VolTankInit, a.IrArea,
                       a.IrDemand, a.RoofA, a.Co, a.ipe, a.Reserve, a.Dewater,
                       a.DWTime, int(a.IrHour), int(a.NPBegin), int(a.NPEnd))


def test_legacy_port_reproduces_original_matlab(reference):
    """Every output of Rain.m (run in GNU Octave) is reproduced."""
    cases, oc, data = reference
    assert len(oc) == len(cases)
    worst = 0.0
    for cid, row in oc.iterrows():
        r = _legacy_run(cases.loc[cid], data)
        for k in legacy.OUTPUT_ORDER:
            x, y = r[k], row[k]
            if np.isnan(y):
                assert np.isnan(x), (cid, k)
                continue
            rel = abs(x - y) / max(abs(y), 1e-12)
            worst = max(worst, rel)
            assert rel < 1e-9, (cid, k, x, y)
    print(f"\nworst relative difference vs Octave: {worst:.2e}")


@pytest.mark.parametrize("rule", ["rasp", "yas", "ybs"])
def test_v2_conserves_mass(rule):
    rng = np.random.default_rng(1)
    rain = np.where(rng.random(20000) < 0.08, rng.gamma(0.6, 4.0, 20000), 0.0)
    dem = rng.uniform(0, 0.05, 20000)
    for cap in (0.5, 2.0, 10.0, 50.0):
        r = model.run_tank(rain, dem, 150.0, cap, rule=rule)
        assert abs(r.mass_balance_error_m3) < 1e-8
        assert np.all(r.storage_m3 >= 0.10 * cap - 1e-12)
        assert np.all(r.storage_m3 <= cap + 1e-12)
        assert np.all(r.yield_m3 <= dem + 1e-15)


def test_rule_ordering():
    """At the same inputs, spill(yas) >= spill(rasp) and yield(ybs) >= yield(rasp)."""
    rng = np.random.default_rng(2)
    rain = np.where(rng.random(5000) < 0.1, rng.gamma(0.6, 6.0, 5000), 0.0)
    dem = rng.uniform(0, 0.2, 5000)
    out = {r: model.run_tank(rain, dem, 300.0, 3.0, rule=r) for r in model.RULES}
    assert out["yas"].spill_m3.sum() >= out["rasp"].spill_m3.sum() - 1e-9
    assert out["ybs"].yield_m3.sum() >= out["rasp"].yield_m3.sum() - 1e-9


def _legacy_series(a, data):
    p, m = data[int(a.climate)]
    return legacy._rain_core(
        np.ascontiguousarray(p, float), np.ascontiguousarray(m, np.int64),
        float(a.VolTank), float(a.VolTankInit), float(a.IrArea),
        float(a.IrDemand), float(a.RoofA), float(a.Co), float(a.ipe),
        float(a.Reserve), float(a.Dewater), float(a.DWTime), int(a.IrHour),
        int(a.NPBegin), int(a.NPEnd))


def test_v2_matches_legacy_where_defects_are_inactive(reference):
    """With the legacy demand and record length, v2 ('rasp' rule) gives the
    same yield and spill totals as Rain.m in every case in which the original
    program conserves mass (i.e. defect D2 is not triggered)."""
    cases, oc, data = reference
    n_compared = 0
    for cid, a in cases[cases.Dewater == 1].iterrows():
        Runoff, CS, Spill, InSpill, Outflow, TD, Deficit = _legacy_series(a, data)
        nd = CS.shape[0]
        nloop = nd - (int(a.DWTime // 24) + 1)
        end_store = CS[nloop, 0]  # tentative storage carried into the unsimulated days
        resid = (a.VolTankInit + Runoff.sum() - Outflow.sum() - Spill.sum()
                 - end_store)
        if abs(resid) > 1e-9:
            continue  # D2 triggered: original program does not conserve mass
        p, m = data[int(a.climate)]
        dates = pd.date_range("1981-01-01", periods=nd, freq="D")[:nloop]
        dem = model.rasp2018_demand_hourly(dates, a.IrArea, a.ipe,
                                           legacy_indoor_hours=True)
        rain_mm = p[:nloop].ravel() * model.HUNDREDTH_INCH_MM
        r = model.run_tank(rain_mm, dem, a.RoofA, a.VolTank, runoff_coef=a.Co,
                           reserve_frac=a.Reserve,
                           init_frac=a.VolTankInit / a.VolTank, rule="rasp")
        pending = max(end_store - a.VolTank, 0.0)  # spill Rain.m would book next hour
        assert np.isclose(r.inflow_m3.sum(), Runoff.sum(), rtol=1e-12)
        assert np.isclose(r.demand_m3.sum(), TD.sum(), rtol=1e-12)
        assert np.isclose(r.yield_m3.sum(), Outflow.sum(), rtol=1e-10, atol=1e-9)
        assert np.isclose(r.spill_m3.sum(), Spill.sum() + pending, rtol=1e-10,
                          atol=1e-9)
        n_compared += 1
    assert n_compared >= 0.5 * (cases.Dewater == 1).sum()
    print(f"\nv2 vs legacy compared on {n_compared} mass-conserving cases")


def test_batch_matches_series():
    rng = np.random.default_rng(3)
    T = 8760
    rain = np.where(rng.random(T) < 0.07, rng.gamma(0.6, 5.0, T), 0.0)
    profiles = np.vstack([np.full(T, 0.01), rng.uniform(0, 0.03, T)])
    K = 6
    roof = np.array([80, 150, 300, 80, 150, 300.0])
    cap = np.array([1, 5, 20, 2, 10, 40.0])
    coef = np.full(K, 0.9)
    loss = np.zeros(K)
    pidx = np.array([0, 0, 0, 1, 1, 1])
    for rule in (0, 1, 2):
        out = model.simulate_batch(rain, roof, coef, loss, cap, profiles, pidx,
                                   0.1, 0.5, rule, 0.0)
        for k in range(K):
            name = [n for n, v in model.RULES.items() if v == rule][0]
            r = model.run_tank(rain, profiles[pidx[k]], roof[k], cap[k],
                               rule=name)
            assert np.isclose(out[k, 0], r.yield_m3.sum())
            assert np.isclose(out[k, 1], r.spill_m3.sum())
            assert np.isclose(out[k, 7], r.storage_m3[-1])


def test_annual_batch_matches_series_and_skips_gaps():
    rng = np.random.default_rng(4)
    T = 365 * 5
    rain = np.where(rng.random(T) < 0.3, rng.gamma(0.7, 10, T), 0.0)
    rain[200:260] = np.nan
    yrs = np.repeat(np.arange(5), 365).astype(np.int64)
    et0 = 3 + 2 * np.sin(np.arange(T) / 365 * 2 * np.pi)
    irr = model.soil_irrigation_mm(rain, et0, et0 > 3.5, 0.8, 25.0, 0.8)
    assert np.all(irr[200:260] == 0)
    roof = np.array([100.0, 250.0])
    cap = np.array([2.0, 10.0])
    ind = np.array([0.15, 0.0])
    ia = np.array([0.0, 250.0])
    for rule in (0, 1, 2):
        out = model.annual_batch(rain, yrs, 5, 20.0, irr, roof, np.full(2, 0.9),
                                 np.zeros(2), cap, ind, ia, 0.1, 0.5, rule, 0)
        assert out[0, 0, 6] == 60 and out[0, 1:, 6].sum() == 0
        ok = ~np.isnan(rain)
        name = [n for n, v in model.RULES.items() if v == rule][0]
        for k in range(2):
            dem = np.where(ok, ind[k] + ia[k] * irr / 1000, 0.0)
            r = model.run_tank(np.where(ok, rain, 0.0), dem, roof[k], cap[k], rule=name)
            assert np.isclose(out[k, :, 0].sum(), r.yield_m3.sum())
            assert np.isclose(out[k, :, 2].sum(), r.spill_m3.sum())
            big = ok & (np.nan_to_num(rain) >= 20.0)
            assert np.isclose(out[k, :, 5].sum(), r.spill_m3[big].sum())
