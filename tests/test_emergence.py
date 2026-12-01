"""Unit tests of rasp.emergence on synthetic series with known answers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rasp import emergence as em  # noqa: E402

DEPTHS = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 120, 160, 220, 300.0])


def test_window_sums():
    x = np.arange(10.0)[None, :]
    np.testing.assert_allclose(em.window_sums(x, 3)[0], [3, 6, 9, 12, 15, 18, 21, 24])


def test_depth_at_target_log_interpolation_and_flags():
    lam = np.vstack([0.1 * np.log(DEPTHS) + 0.3,           # crosses 0.8 at exp(5)
                     np.full(DEPTHS.size, 0.9),             # met at smallest depth
                     np.full(DEPTHS.size, 0.5),             # never met
                     np.r_[np.nan, np.full(DEPTHS.size - 1, 0.9)]])
    d, f = em.depth_at_target(lam, DEPTHS, 0.8)
    assert np.isclose(d[0], np.exp(5.0), rtol=1e-12) and f[0] == 0
    assert d[1] == 1 and f[1] == 1
    assert np.isnan(d[2]) and f[2] == 2
    assert np.isnan(d[3]) and f[3] == 3
    v = em.value_at_depth(lam[:, :, None], DEPTHS, d)
    assert np.isclose(v[0, 0], 0.8)


def test_lapse_years():
    end = np.arange(2010, 2101)
    a = np.full((3, end.size), 0.85)
    a[0, end >= 2060] = 0.75                 # persistent from 2060
    a[1, (end >= 2040) & (end < 2050)] = 0.7  # temporary dip
    a[1, end >= 2090] = 0.7                  # then persistent from 2090
    first, pers = em.lapse_years(a, end, 0.8)
    assert first[0] == 2060 and pers[0] == 2060
    assert first[1] == 2040 and pers[1] == 2090
    assert np.isnan(first[2]) and np.isnan(pers[2])


def test_emergence_detects_known_trend_and_ignores_noise():
    rng = np.random.default_rng(0)
    years = np.arange(1981, 2101)
    n = 200
    e = np.zeros((n, years.size))
    for t in range(years.size):  # AR(1) noise, r1 = 0.3, sd 0.05
        e[:, t] = (0.3 * e[:, t - 1] if t else 0) + rng.normal(0, 0.05 * np.sqrt(1 - 0.09), n)
    trend = np.where(years > 2030, -0.003 * (years - 2030), 0.0)
    a = 0.8 + e
    b = 0.8 + e + trend
    valid = np.ones_like(a, bool)
    ra = em.emergence(a, years, valid, 30, (1981, 2010))
    rb = em.emergence(b, years, valid, 30, (1981, 2010))
    assert np.isnan(ra["toe"]).mean() > 0.8           # stationary: rarely emerges
    assert np.isfinite(rb["toe"]).mean() > 0.95       # trend: nearly always emerges
    # signal of 2071-2100 window: mean trend over 2071-2100 = -0.003*(55.5)
    assert abs(np.median(rb["signal"][:, -1]) + 0.003 * 55.5) < 0.02
    assert abs(np.median(ra["r1"]) - 0.3) < 0.08
    # noise of a 30-yr mean: 0.05 / sqrt(30 (1-r)/(1+r)) ~ 0.0124
    assert abs(np.median(ra["noise30"]) - 0.05 / np.sqrt(30 * 0.7 / 1.3)) < 0.004
