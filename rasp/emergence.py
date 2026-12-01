"""Design-rule lapse and time of emergence for tank reliabilities.

Notation: arrays have leading dimensions N (any flattened set of urban
areas, designs and indicators), then depth (nd) and/or year (ny).

Reliabilities are ratios of sums: over a window, lambda_WS = sum(yield) /
sum(demand) and lambda_RC = 1 - sum(spill) / sum(inflow).

Time of emergence follows Hawkins and Sutton (2009, 2012): the forced
response is a polynomial (order 4) fitted to the annual series 1981-2100;
the signal of a 30-year window is the mean of the fitted curve over the
window minus its mean over the baseline window; the noise is the standard
deviation of the annual residuals, converted to the standard deviation of a
30-year mean with the effective sample size n_eff = w (1 - r1) / (1 + r1),
where r1 is the lag-1 autocorrelation of the residuals. The time of
emergence is the end year of the first window from which |S| / N stays at
or above the threshold through the last window.
"""
from __future__ import annotations

import numpy as np


def window_sums(x: np.ndarray, w: int) -> np.ndarray:
    """Moving sums of length w along the last axis (no NaN handling)."""
    c = np.cumsum(x, axis=-1, dtype=np.float64)
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), c], axis=-1)
    return c[..., w:] - c[..., :-w]


def depth_at_target(lam: np.ndarray, depths: np.ndarray, target: float):
    """Storage depth at which lam (N, nd), non-decreasing in depth, first
    reaches target, by linear interpolation in log(depth).
    Returns (d*, flag): flag 0 interpolated, 1 met at the smallest depth,
    2 not met at the largest depth (d* = NaN), 3 undefined (NaN input)."""
    lam = np.asarray(lam, float)
    ld = np.log(depths)
    N, nd = lam.shape
    d = np.full(N, np.nan)
    flag = np.full(N, 3, np.int8)
    ok = np.isfinite(lam).all(axis=1)
    above = lam >= target
    first = np.where(above.any(axis=1), above.argmax(axis=1), nd)
    m1 = ok & (first == 0)
    d[m1], flag[m1] = depths[0], 1
    m2 = ok & (first == nd)
    flag[m2] = 2
    m0 = ok & (first > 0) & (first < nd)
    i = first[m0]
    r = np.arange(N)[m0]
    l0, l1 = lam[r, i - 1], lam[r, i]
    frac = np.where(l1 > l0, (target - l0) / np.where(l1 > l0, l1 - l0, 1.0), 1.0)
    d[m0] = np.exp(ld[i - 1] + frac * (ld[i] - ld[i - 1]))
    flag[m0] = 0
    return d, flag


def value_at_depth(lam: np.ndarray, depths: np.ndarray, dstar: np.ndarray) -> np.ndarray:
    """Interpolate lam (N, nd, ...) at depth dstar (N,) in log(depth).
    Depths outside the simulated range return NaN."""
    lam = np.asarray(lam, float)
    ld = np.log(depths)
    N = lam.shape[0]
    out = np.full((N,) + lam.shape[2:], np.nan)
    ok = np.isfinite(dstar) & (dstar >= depths[0]) & (dstar <= depths[-1])
    x = np.log(np.where(ok, dstar, depths[0]))
    i = np.clip(np.searchsorted(ld, x, side="right"), 1, len(ld) - 1)
    f = (x - ld[i - 1]) / (ld[i] - ld[i - 1])
    r = np.arange(N)
    shape = (N,) + (1,) * (lam.ndim - 2)
    v = lam[r, i - 1] * (1 - f.reshape(shape)) + lam[r, i] * f.reshape(shape)
    out[ok] = v[ok]
    return out


def lapse_years(lam30: np.ndarray, end_years: np.ndarray, target: float):
    """First window end year with lam30 < target, and the first end year
    from which lam30 stays below target through the last window.
    NaN windows are ignored for 'stays below'. target may be a scalar or one
    value per row. Returns float arrays (NaN = never)."""
    t = np.asarray(target, float)
    below = lam30 < (t[:, None] if t.ndim == 1 else t)
    valid = np.isfinite(lam30)
    first = np.where(below.any(axis=1), end_years[below.argmax(axis=1)], np.nan)
    # persistent: last window that is not below; lapse is the window after it
    notb = valid & ~below
    any_notb = notb.any(axis=1)
    last_notb = np.where(any_notb, lam30.shape[1] - 1 - notb[:, ::-1].argmax(axis=1), -1)
    pers = np.full(lam30.shape[0], np.nan)
    m = last_notb < lam30.shape[1] - 1
    pers[m] = end_years[last_notb[m] + 1]
    pers[~valid.any(axis=1)] = np.nan
    return first, pers


def emergence(annual: np.ndarray, years: np.ndarray, valid: np.ndarray, w: int,
              base_years: tuple[int, int], order: int = 4, threshold: float = 2.0):
    """Time of emergence of the forced change in a w-year mean.

    annual : (N, ny) annual reliabilities
    valid  : (N, ny) years used in the fit (False for screened years)
    Returns dict with toe (end year, NaN = not emerged), signal (N, nW),
    noise30 (N,), sigma_annual, r1, n_eff, fitted (N, ny)."""
    N, ny = annual.shape
    x = (years - years.mean()) / (years.max() - years.mean())
    V = np.vander(x, order + 1)
    fit = np.full((N, ny), np.nan)
    sig = np.full(N, np.nan)
    r1 = np.full(N, np.nan)
    use = valid & np.isfinite(annual)
    # group rows with the same set of valid years for a shared solve
    keys, inv = np.unique(use, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for g in range(keys.shape[0]):
        m = keys[g]
        if m.sum() < 3 * (order + 1):
            continue
        rows = np.where(inv == g)[0]
        coef, *_ = np.linalg.lstsq(V[m], annual[np.ix_(rows, np.where(m)[0])].T, rcond=None)
        f = (V @ coef).T
        fit[rows] = f
        res = np.where(m, annual[rows] - f, np.nan)
        dof = m.sum() - (order + 1)
        sig[rows] = np.sqrt(np.nansum(res ** 2, axis=1) / dof)
        a, b = res[:, :-1], res[:, 1:]
        both = np.isfinite(a) & np.isfinite(b)
        num = np.nansum(np.where(both, a * b, 0), axis=1)
        den = np.nansum(np.where(np.isfinite(res), res ** 2, 0), axis=1)
        r1[rows] = num / np.where(den > 0, den, np.nan)
    rr = np.clip(r1, -0.9, 0.9)
    n_eff = np.clip(w * (1 - rr) / (1 + rr), 1.0, w)
    noise = sig / np.sqrt(n_eff)
    fm = window_sums(np.nan_to_num(fit), w) / w
    fm[~np.isfinite(fit).all(axis=1)] = np.nan
    i0 = int(np.where(years == base_years[0])[0][0])
    signal = fm - fm[:, [i0]]
    end_years = years[w - 1:]
    sn = np.abs(signal) / noise[:, None]
    above = sn >= threshold
    toe = np.full(N, np.nan)
    ok = np.isfinite(sn).all(axis=1)
    notab = ~above
    last_not = np.where(notab.any(axis=1), above.shape[1] - 1 - notab[:, ::-1].argmax(axis=1), -1)
    m = ok & (last_not < above.shape[1] - 1)
    toe[m] = end_years[last_not[m] + 1]
    return dict(toe=toe, signal=signal, noise30=noise, sigma_annual=sig, r1=r1,
                n_eff=n_eff, fitted=fit, end_years=end_years)
