"""Stage 5, step 30. Main and supplementary figures.

Reads the outputs of steps 24 to 28 and writes SVG (editable text), PDF and
300-dpi PNG files in the style of rasp/figstyle.py to figures\\draft
(or to figures\\nature when the environment variable RWH_FIGSTYLE=nature is set).
State outlines: Natural Earth 1:50m admin-1 (public domain), CONUS only,
stored in data_static\\conus_states_ne50m.geojson.

    python scripts\\s30_figures.py

Every figure has a companion CSV with the numbers plotted (figures\\<style>\\data).
"""
from __future__ import annotations

import sys
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from pyproj import Transformer
from scipy.stats import spearmanr

from common import CODE_DIR, get_logger, load_config, paths

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "scripts"))
from rasp import figstyle as fs  # noqa: E402

cfg = load_config()
log = get_logger("s30_figures", cfg)
P = paths(cfg)
OUT = P["root"] / "figures" / ("nature" if fs.NATURE else "draft")
DATA = OUT / "data"
SC = {"ssp245": ("SSP2-4.5", "#2b6cb0"), "ssp370": ("SSP3-7.0", "#c0561b")}
BASE_COL = fs.SLATE
NOT_MET = "#bdbdbd"
ALB = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)


def ratio_cmap(vmin=0.8, vcenter=1.0, vmax=2.0, base="RdBu_r"):
    """Diverging map on a linear scale with the neutral colour at vcenter."""
    c = plt.get_cmap(base)
    f = (vcenter - vmin) / (vmax - vmin)
    pos = np.r_[np.linspace(0, f, 64), np.linspace(f, 1, 192)[1:]]
    col = np.r_[np.linspace(0, 0.5, 64), np.linspace(0.5, 1, 192)[1:]]
    return mcolors.LinearSegmentedColormap.from_list("ratio", list(zip(pos, c(col)))), \
        mcolors.Normalize(vmin=vmin, vmax=vmax)


# ---------------------------------------------------------------- helpers
def first_member(df):
    r = df.realisation.str.extract(r"r(\d+)", expand=False).astype(float)
    return df[r == r.groupby([df.model, df.scenario]).transform("min")]


def ua_xy():
    sp = pd.read_parquet(P["processed"] / "study_points.parquet")
    c = sp.groupby("UACE20")[["lon", "lat"]].mean()
    x, y = ALB.transform(c.lon.to_numpy(), c.lat.to_numpy())
    return c.assign(x=x, y=y)


def states():
    return gpd.read_file(CODE_DIR / "data_static" / "conus_states_ne50m.geojson").to_crs("EPSG:5070")


def basemap(ax, st):
    st.plot(ax=ax, facecolor="#f4f4f4", edgecolor="#8c8c8c", linewidth=0.5, zorder=0)
    ax.set_axis_off()
    ax.set_aspect("equal")
    xmin, ymin, xmax, ymax = st.total_bounds
    ax.set_xlim(xmin - 5e4, xmax + 5e4)
    ax.set_ylim(ymin - 5e4, ymax + 5e4)


def map_points(ax, st, xy, values, cmap, norm, label, missing_label=None, extend="both",
               size=46, missing=None, legend=True):
    """values: Series indexed by UACE20. missing: index of urban areas shown in grey."""
    basemap(ax, st)
    v = values.dropna()
    v = v[np.isfinite(v)]
    if missing is not None and len(missing):
        m = xy.reindex(missing).dropna()
        ax.scatter(m.x, m.y, s=size * 0.55, c=NOT_MET, edgecolors="#6e6e6e", linewidths=0.3, zorder=2)
    beyond = values[np.isinf(values)].index
    p = xy.reindex(v.index)
    order = np.argsort(np.abs(v.to_numpy() - getattr(norm, "vcenter", np.nanmedian(v.to_numpy()))))
    sc = ax.scatter(p.x.to_numpy()[order], p.y.to_numpy()[order], c=v.to_numpy()[order], cmap=cmap,
                    norm=norm, s=size, edgecolors="black", linewidths=0.3, zorder=3)
    if len(beyond):
        b = xy.reindex(beyond).dropna()
        ax.scatter(b.x, b.y, s=size, c=[plt.get_cmap(cmap)(1.0)], marker="^", edgecolors="black",
                   linewidths=0.4, zorder=4)
    cb = plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=35,
                      extend=extend)
    cb.set_label(label)
    cb.outline.set_linewidth(0.8)
    handles = []
    if missing is not None and len(missing) and missing_label:
        handles.append(Line2D([], [], marker="o", ls="", mfc=NOT_MET, mec="#6e6e6e", ms=7,
                              label=missing_label))
    if len(beyond):
        handles.append(Line2D([], [], marker="^", ls="", mfc=plt.get_cmap(cmap)(1.0), mec="black",
                              ms=8, label="0.8 not reachable at 300 mm by 2071-2100"))
    if handles and legend:
        ax.legend(handles=handles, loc="lower left", fontsize=13, frameon=True, borderpad=0.3,
                  bbox_to_anchor=(0.0, -0.02))
    return handles


def ecdf(ax, v, **kw):
    v = np.sort(np.asarray(v, float))
    v = v[~np.isnan(v)]
    v = np.where(np.isinf(v), 1e9, v)
    ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", **kw)


def save(fig, name, table: pd.DataFrame | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    fs.save(fig, str(OUT / name))
    if table is not None:
        table.to_csv(DATA / f"{name}.csv", index=False)
    log.info("written %s", name)


# ---------------------------------------------------------------- data
def load():
    d = {}
    d["xy"] = ua_xy()
    d["st"] = states()
    rs = pd.read_csv(P["results"] / "followup" / "summary_rain_signal_ua.csv", dtype={"UACE20": str})
    d["rain"] = rs
    w = pd.read_csv(P["results"] / "emergence_transient" / "warming_by_ua.csv", dtype={"UACE20": str})
    d["warm"] = (w.groupby(["scenario", "period", "UACE20"])[["dT_annual_c", "dT_JJA_c"]].median()
                 .reset_index())
    d["tsum"] = pd.read_parquet(P["results"] / "emergence_transient" / "ensemble_summary.parquet")
    d["tmet"] = first_member(pd.read_parquet(P["results"] / "emergence_transient" / "member_metrics.parquet"))
    lens = P["results"] / "emergence" / "lens_noise_check.parquet"
    d["lens"] = pd.read_parquet(lens) if lens.exists() else None
    d["cob"] = first_member(pd.read_parquet(P["results"] / "followup" / "cobenefit_members.parquet"))
    d["cso"] = pd.read_csv(P["results"] / "cso" / "cso_ua_summary.csv", dtype={"UACE20": str})
    d["svi"] = pd.read_csv(P["results"] / "equity" / "svi_quartile_summary.csv")
    d["sub"] = pd.read_csv(P["results"] / "subdaily" / "summary.csv", dtype={"UACE20": str})
    return d


# ---------------------------------------------------------------- figures
def fig1_climate(d):
    sc = "ssp370"
    r = d["rain"][d["rain"].scenario == sc].set_index("UACE20")
    w = d["warm"][(d["warm"].scenario == sc) & (d["warm"].period == "2071-2100")].set_index("UACE20")
    fig, axs = plt.subplots(2, 2, figsize=(17, 11.5))
    pct = mcolors.TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20)
    map_points(axs[0, 0], d["st"], d["xy"], 100 * r.annual_mm, "BrBG", pct, "Annual rainfall change (%)")
    map_points(axs[0, 1], d["st"], d["xy"], 100 * r.JJA_mm, "BrBG", pct, "Summer (JJA) rainfall change (%)")
    map_points(axs[1, 0], d["st"], d["xy"], 100 * r.JJA_dry_spell_mean_d, "BrBG_r", pct,
               "Change in mean summer dry-spell length (%)")
    map_points(axs[1, 1], d["st"], d["xy"], w.dT_annual_c, "OrRd",
               mcolors.Normalize(vmin=2, vmax=6), "Annual warming (°C)", extend="both")
    fs.panel_letters(axs.ravel(), x=0.0, y=0.98)
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    t = pd.DataFrame({"annual_pct": 100 * r.annual_mm, "JJA_pct": 100 * r.JJA_mm,
                      "JJA_dry_spell_pct": 100 * r.JJA_dry_spell_mean_d}).join(w[["dT_annual_c", "dT_JJA_c"]])
    save(fig, "Fig1_climate_signal_ssp370", t.reset_index())


def fig2_storage(d):
    s = d["tsum"]
    fig = plt.figure(figsize=(17, 13.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.30, wspace=0.18)
    cmap, norm = ratio_cmap()
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    sel = s[s.scenario == "ssp370"].set_index(["design", "UACE20"])
    allua = d["xy"].index
    handles = []
    for ax, des, title in ((axA, "SF2_irr1_w0", "Rainfall change only"),
                           (axB, "SF2_irr1_wT", "Rainfall change and model warming")):
        v = sel.loc[des].ratio_late_median.reindex(allua)
        miss = v[v.isna()].index
        h = map_points(ax, d["st"], d["xy"], v, cmap, norm,
                       "Storage needed in 2071-2100 / 1981-2010 design",
                       missing_label="0.8 not reachable at 300 mm in 1981-2010", missing=miss,
                       legend=False)
        if len(h) > len(handles):
            handles = h
        ax.set_title(title, fontsize=20, pad=4)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=2, fontsize=15)
    rows = []
    for k, cls in enumerate(("SF", "MF")):
        ax = fig.add_subplot(gs[1, k])
        for scn, (lab, col) in SC.items():
            for case, ls, txt in (("w0", (0, (4, 2)), "rainfall only"), ("wT", "-", "with warming")):
                v = s[(s.scenario == scn) & (s.design == f"{cls}2_irr1_{case}")].ratio_late_median
                ecdf(ax, v, color=col, ls=ls, lw=2.2, label=f"{lab}, {txt}")
                vv = v.dropna()
                rows.append({"cls": cls, "scenario": scn, "case": case, "n_ua": len(vv),
                             "median": np.median(vv), "p90": np.quantile(vv, .9),
                             "share_ge_1p25": float((vv >= 1.25).mean()),
                             "share_beyond_range": float(np.isinf(vv).mean())})
        ax.axvline(1, color="black", lw=0.8)
        ax.set_xlim(0.8, 2.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Storage ratio, 2071-2100 / 1981-2010")
        ax.set_ylabel("Cumulative share of urban areas")
        ax.set_title("Single-family, median roof" if cls == "SF" else "Multifamily, median roof",
                     fontsize=19, pad=4)
        if k == 0:
            ax.legend(loc="lower right", fontsize=14)
    fs.panel_letters([axA, axB] + fig.axes[-2:], x=0.0, y=1.0)
    save(fig, "Fig2_design_storage_irrigation", pd.DataFrame(rows))


def emerged_share_by_year(tm, design, scn, years):
    x = tm[(tm.design == design) & (tm.scenario == scn)]
    out = []
    for y in years:
        f = x.assign(e=x.toe <= y).groupby("UACE20").e.mean()
        out.append(float((f >= 0.5).mean()))
    return np.array(out)


def fig3_emergence(d):
    tm = d["tmet"]
    years = np.arange(2010, 2101)
    fig = plt.figure(figsize=(17, 15))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.25], hspace=0.22, wspace=0.25)
    axA = fig.add_subplot(gs[0, 0])
    rows = []
    for scn, (lab, col) in SC.items():
        for case, ls, txt in (("w0", (0, (4, 2)), "rainfall only"), ("wT", "-", "with warming")):
            sh = emerged_share_by_year(tm, f"SF2_irr1_{case}", scn, years)
            axA.plot(years, 100 * sh, color=col, ls=ls, lw=2.2, label=f"{lab}, {txt}")
            rows += [{"scenario": scn, "case": case, "window_end": y, "share_ua_pct": 100 * v}
                     for y, v in zip(years, sh)]
    axA.set_xlim(2010, 2100)
    axA.set_ylim(0, 60)
    axA.set_xlabel("End year of 30-year window")
    axA.set_ylabel("Urban areas with emergence\nin ≥ 50% of models (%)")
    axA.legend(loc="upper left", fontsize=14)
    # B: map of emergence year (with warming, SSP3-7.0)
    axB = fig.add_subplot(gs[1, :])
    x = tm[(tm.design == "SF2_irr1_wT") & (tm.scenario == "ssp370")]
    yr = {}
    for ua, g in x.groupby("UACE20"):
        t = np.sort(np.where(np.isnan(g.toe), np.inf, g.toe))
        k = int(np.ceil(0.5 * len(t))) - 1
        yr[ua] = t[k]
    yr = pd.Series(yr).reindex(d["xy"].index)
    ts = d["tsum"]
    ok = set(ts[(ts.scenario == "ssp370") & (ts.design == "SF2_irr1_wT") & ts.d0_mm_median.notna()].UACE20)
    unatt = [u for u in yr.index if u not in ok]
    never = [u for u in yr.index if u in ok and not np.isfinite(yr[u])]
    h = map_points(axB, d["st"], d["xy"], yr.where(np.isfinite(yr)), "viridis_r",
                   mcolors.Normalize(vmin=2040, vmax=2100),
                   "Window end year when ≥ 50% of models show emergence\n"
                   "(single-family irrigation design, SSP3-7.0, with warming)",
                   missing_label="0.8 not reachable at 300 mm in 1981-2010", missing=unatt,
                   extend="neither", legend=False)
    nv = d["xy"].reindex(never)
    axB.scatter(nv.x, nv.y, s=46, facecolors="white", edgecolors="black", linewidths=0.6, zorder=3)
    h.append(Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=7,
                    label="no emergence by 2071-2100"))
    axB.legend(handles=h, loc="lower left", fontsize=14, bbox_to_anchor=(0.0, 0.0))
    # C: LENS check
    axC = fig.add_subplot(gs[0, 1])
    if d["lens"] is not None:
        L = d["lens"]
        L = L[L.indicator == "WS"].ratio_residual_to_lens.replace([np.inf, -np.inf], np.nan).dropna()
        axC.hist(L.clip(0.3, 2.0), bins=np.arange(0.3, 2.01, 0.05), color=fs.STEEL, edgecolor="black", lw=0.5)
        axC.axvline(1, color=fs.RED, ls=(0, (3.7, 1.6)), lw=2)
        axC.set_xlabel("Residual-based noise / CESM2-LENS spread")
        axC.set_ylabel("Urban area-design cases")
        fs.stat_box(axC, f"median {L.median():.2f}\n5th-95th {L.quantile(.05):.2f}-{L.quantile(.95):.2f}",
                    loc=(0.62, 0.95))
    fs.panel_letters([axA, axC, axB], x=0.0, y=1.02)
    save(fig, "Fig3_emergence", pd.DataFrame(rows))


def fig4_mechanism(d):
    s = d["tsum"]
    r = d["rain"]
    xy = d["xy"]
    fig, axs = plt.subplots(1, 3, figsize=(21, 6.8), gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.3})
    x = (s[(s.scenario == "ssp370") & (s.design == "SF2_irr1_w0")][["UACE20", "ratio_late_median"]]
         .merge(r[r.scenario == "ssp370"], on="UACE20").merge(xy[["lat"]].reset_index(), on="UACE20"))
    x = x[np.isfinite(x.ratio_late_median)]
    for ax, col, lab in ((axs[0], "JJA_dry_spell_mean_d", "Change in mean summer dry spell (%)"),
                         (axs[1], "annual_mm", "Change in annual rainfall (%)")):
        sc = ax.scatter(100 * x[col], x.ratio_late_median, c=x.lat, cmap="cividis", s=30,
                        edgecolors="black", linewidths=0.25, vmin=25, vmax=48)
        rho = spearmanr(x[col], x.ratio_late_median).statistic
        fs.stat_box(ax, f"Spearman ρ = {rho:.2f}\nn = {len(x)}")
        ax.set_xlabel(lab)
        ax.axhline(1, color="black", lw=0.8)
        ax.set_ylim(0.75, 1.8)
    axs[0].set_ylabel("Storage ratio, 2071-2100 / 1981-2010\n(rainfall change only)")
    cax = axs[1].inset_axes([0.60, 0.16, 0.36, 0.04])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("Latitude (°N)", fontsize=14)
    cb.ax.tick_params(labelsize=13)
    # C: rainfall only vs with warming by latitude band, both scenarios
    ax = axs[2]
    bands = pd.cut(xy.lat, [24, 31, 36, 41, 50], labels=["< 31°N", "31-36°N", "36-41°N", "> 41°N"])
    rows = []
    for scn in SC:
        for case in ("w0", "wT"):
            v = s[(s.scenario == scn) & (s.design == f"SF2_irr1_{case}")].set_index("UACE20").ratio_late_median
            g = v.groupby(bands.reindex(v.index), observed=True).median()
            for b, val in g.items():
                rows.append({"scenario": scn, "case": case, "band": str(b), "median_ratio": val,
                             "n": int((bands.reindex(v.index) == b).sum())})
    t = pd.DataFrame(rows)
    labs = ["< 31°N", "31-36°N", "36-41°N", "> 41°N"]
    wdt = 0.2
    for i, (scn, case) in enumerate([("ssp245", "w0"), ("ssp245", "wT"), ("ssp370", "w0"), ("ssp370", "wT")]):
        lab, col = SC[scn]
        v = t[(t.scenario == scn) & (t.case == case)].set_index("band").median_ratio.reindex(labs)
        ax.bar(np.arange(4) + (i - 1.5) * wdt, v - 1, bottom=1, width=wdt * 0.9,
               color=col if case == "wT" else "white", edgecolor=col, lw=1.5,
               hatch=None if case == "wT" else "//",
               label=f"{lab}, {'with warming' if case == 'wT' else 'rainfall only'}")
    ax.set_xticks(np.arange(4), labs)
    ax.axhline(1, color="black", lw=0.8)
    ax.set_ylim(0.9, 1.85)
    ax.set_ylabel("Median storage ratio, 2071-2100")
    ax.legend(fontsize=13, loc="upper left")
    fs.panel_letters(axs, x=0.0, y=1.02)
    save(fig, "Fig4_mechanism", pd.concat([x.assign(panel="A_B"), t.assign(panel="C")], ignore_index=True))


def fig5_stormwater(d):
    c = d["cob"]
    c = c[c.design.str[2] == "2"].assign(case=lambda z: z.design.str.split("_", n=1).str[1],
                                         cls=lambda z: z.design.str[:2])
    keep = [("SF", "indoor", "SF\ntoilet"), ("SF", "irr1_w0", "SF\nirrig."),
            ("MF", "indoor", "MF\ntoilet"), ("MF", "irr1_w0", "MF\nirrig."),
            ("NR", "nr1", "NR")]
    fig, axs = plt.subplots(1, 3, figsize=(22, 6.8),
                            gridspec_kw={"width_ratios": [1.1, 1.1, 1], "wspace": 0.32})
    rows = []
    for ax, ind, ylab in ((axs[0], "RC", "Share of roof runoff captured"),
                          (axs[1], "ER", "Share of large-storm runoff retained")):
        for j, (cls, case, lab) in enumerate(keep):
            g = c[(c.cls == cls) & (c.case == case)]
            vals = [g[g.scenario == "ssp370"][f"{ind}_base"].median()] + \
                   [g[g.scenario == s_][f"{ind}_late"].median() for s_ in SC]
            for k, (v, col, hatch) in enumerate(zip(vals, [BASE_COL] + [SC[s_][1] for s_ in SC], [None, None, None])):
                ax.bar(j + (k - 1) * 0.27, v, width=0.25, color=col, edgecolor="black", lw=0.6)
            rows.append({"indicator": ind, "design": f"{cls}2_{case}", "base_1981_2010": vals[0],
                         "ssp245_2071_2100": vals[1], "ssp370_2071_2100": vals[2],
                         "d0_ws_mm_median": g.d0_ws_mm.median()})
        ax.set_xticks(range(len(keep)), [k[2] for k in keep], fontsize=16)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 1)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=BASE_COL, ec="black", label="1981-2010")] + \
         [plt.Rectangle((0, 0), 1, 1, fc=col, ec="black", label=f"{lab}, 2071-2100") for lab, col in SC.values()]
    axs[0].legend(handles=hs, loc="upper left", fontsize=14)
    # C: CSO urban areas, large-storm retention vs storage depth
    ax = axs[2]
    cs = d["cso"]
    for scn, per in (("ssp370", "base"), ("ssp245", "late"), ("ssp370", "late")):
        lab, col = SC[scn]
        g = cs[(cs.scenario == scn) & (cs.period == per)].groupby("depth_mm").ER_median.median()
        ax.plot(g.index, g.values, color=BASE_COL if per == "base" else col,
                ls=(0, (4, 2)) if per == "base" else "-", lw=2.2, marker="o", ms=5,
                label="1981-2010" if per == "base" else f"{lab}, 2071-2100")
    ax.set_xscale("log")
    ax.set_xlabel("Storage depth over roof (mm)")
    ax.set_ylabel("Large-storm runoff retained")
    ax.set_ylim(0, 0.4)
    ax.legend(fontsize=14, loc="upper left")
    nua = cs.UACE20.nunique()
    vb = cs.pivot_table(index=["scenario", "UACE20", "depth_mm"], columns="period", values="V_big_Mm3_median")
    inc = (vb.late / vb.base - 1).groupby(level=0).median()
    fs.stat_box(ax, f"{nua} urban areas with CSO outfalls\nlarge-storm roof runoff, 2071-2100:\n"
                    f"+{100 * inc['ssp245']:.0f}% (SSP2-4.5), +{100 * inc['ssp370']:.0f}% (SSP3-7.0)",
                loc=(0.43, 0.27))
    fs.panel_letters(axs, x=0.0, y=1.02)
    save(fig, "Fig5_stormwater", pd.DataFrame(rows))


def fig6_equity(d):
    q = d["svi"]
    q = q[q.indicator == "WS"]
    warm = (q.case == "irr1_wT").any()
    cases = (("indoor", "//", "toilet"), ("irr1_wT" if warm else "irr1_w0", None,
                                           "irrigation, with warming" if warm else "irrigation"))
    fig, axs = plt.subplots(2, 2, figsize=(17, 12.5), gridspec_kw={"wspace": 0.28, "hspace": 0.32})
    axs = axs.ravel()
    lab_q = ["Q1\nleast", "Q2", "Q3", "Q4\nmost"]
    a = q[(q.scenario == "ssp370") & (q.case == "indoor")].sort_values("svi_q")
    axs[0].bar(range(4), a.sf_roof_mean_m2, color=fs.STEEL, edgecolor="black", width=0.6)
    axs[0].set_ylabel("Mean single-family roof (m²)")
    rows = [a.assign(panel="A")]
    panels = ((axs[1], "frac_target_unattainable", "Share of buildings where 0.8 is not\nreachable at 300 mm in 1981-2010", "B"),
              (axs[2], "frac_lapsed", "Share of models in which the\n1981-2010 design lapses", "C"),
              (axs[3], "ratio_late_median", "Storage ratio, 2071-2100\n(building-weighted median)", "D"))
    handles = []
    for ax, metric, ylab, pl in panels:
        k = 0
        for scn, (lab, col) in SC.items():
            for case, hatch, txt in cases:
                b = q[(q.scenario == scn) & (q.case == case)].sort_values("svi_q")
                base = 1.0 if metric == "ratio_late_median" else 0.0
                h = ax.bar(np.arange(4) + (k - 1.5) * 0.2, b[metric] - base, bottom=base, width=0.18,
                           color=col if case != "indoor" else "white", edgecolor=col, hatch=hatch, lw=1.4,
                           label=f"{lab}, {txt}")
                if pl == "B":
                    handles.append(h)
                rows.append(b.assign(panel=pl))
                k += 1
        ax.set_ylabel(ylab)
    for ax in axs:
        ax.set_xticks(range(4), lab_q)
        ax.set_xlabel("SVI quartile (social vulnerability)")
    fin = q.ratio_late_median[np.isfinite(q.ratio_late_median)]
    axs[3].axhline(1, color="black", lw=0.8)
    axs[3].set_ylim(0.95, float(fin.max()) + 0.08 if len(fin) else 1.2)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=4, fontsize=14)
    fs.panel_letters(axs, x=0.0, y=1.02)
    name = "Fig6_equity" if warm else "Fig6_equity_rainfall_only"
    save(fig, name, pd.concat(rows, ignore_index=True))


def figS_subdaily(d):
    s = d["sub"]
    fig, axs = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"wspace": 0.32})
    rows = []
    for (des, lab), col in zip([("SF2_indoor", "SF toilet"), ("SF2_irr1_w0", "SF irrigation"),
                                ("NR2_nr1", "NR, D = mean runoff")], [fs.NAVY, "#c0561b", fs.GREEN]):
        g = s[s.design == des].groupby("depth_mm")
        m = g.WS_current_daily_minus_hourly.median()
        lo, hi = g.WS_current_daily_minus_hourly.quantile(.05), g.WS_current_daily_minus_hourly.quantile(.95)
        axs[0].plot(m.index, m.values, color=col, lw=2.2, marker="o", ms=5, label=lab)
        axs[0].fill_between(m.index, lo.values, hi.values, color=col, alpha=0.15, lw=0)
        e = g.WS_change_error_daily.apply(lambda v: v.abs().quantile(.95))
        axs[1].plot(e.index, e.values, color=col, lw=2.2, marker="o", ms=5, label=lab)
        rows.append(pd.DataFrame({"design": des, "depth_mm": m.index, "median_daily_minus_hourly": m.values,
                                  "p05": lo.values, "p95": hi.values, "abs_change_error_p95": e.values}))
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("Storage depth over roof (mm)")
    axs[0].axhline(0, color="black", lw=0.8)
    axs[0].set_ylabel("Daily minus hourly water-supply\nreliability (current climate)")
    axs[1].set_ylabel("95th pct |error| in PGW change\nfrom daily simulation")
    axs[0].legend(fontsize=14, loc="lower right")
    fs.panel_letters(axs, x=0.0, y=1.02)
    save(fig, "FigS1_hourly_vs_daily", pd.concat(rows, ignore_index=True))


def main():
    warnings.filterwarnings("ignore")
    fs.use()
    d = load()
    for f in (fig1_climate, fig2_storage, fig3_emergence, fig4_mechanism, fig5_stormwater,
              fig6_equity, figS_subdaily):
        try:
            f(d)
        except Exception as e:  # report and continue with the next figure
            log.exception("%s failed: %s", f.__name__, e)
    log.info("done; figures in %s", OUT)


if __name__ == "__main__":
    main()
