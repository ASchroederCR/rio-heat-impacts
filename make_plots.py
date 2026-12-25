"""Static figures -> plots/*.png. Run after process_data.py, fetch_forecast.py and mortality.py."""
import json, os
import geopandas as gpd, matplotlib; matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from process_data import p
from mortality import exposure_points
import downscale as ds

DARK = os.environ.get("FIG_THEME") == "dark"      # dark set goes to plots/dark, matching the page's dark mode
if DARK:
    BG, INK, INK2, GRID, ND = "#191919", "#efefef", "#9c9c9c", "#333333", "#333333"
    C = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
    SEQ = ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]        # low values recede into the background
    LAND, DOT, DOT2, SHADE, MID, CTRL = "#2a2a2a", "#7d7d79", "#7d7d79", "#262626", "#383838", "#9c9c97"
else:
    BG, INK, INK2, GRID, ND = "white", "#191919", "#666666", "#e2e2de", "#e4e4e0"
    C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    SEQ = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    LAND, DOT, DOT2, SHADE, MID, CTRL = "#f1f1ee", "#b9b9b3", "#a9a9a3", "#f4f4f1", "#efefef", "#8a8a85"
ONFILL = "#191919"
COH = {"n0_4": "0–4", "n5_14": "5–14", "n15_59": "15–59", "n60_69": "60–69", "n70": "70+"}
for w in (400, 700): font_manager.fontManager.addfont(p("fonts", f"Roboto-{w}.ttf"))
plt.rcParams.update({"font.family": ["Roboto", "DejaVu Sans"], "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": False, "savefig.dpi": 170, "figure.facecolor": BG, "axes.facecolor": BG})
SRC = "Heat: HeatReady downscaled daily maximum heat index, average Sep 1–Dec 8, 2026. Population: IBGE Census 2022. Santa Cruz and Jacarepaguá have no downscaled data;\nthey, Gericinó and bairros under 2,000 people are excluded. The model gives each value a wide margin (about ±3.8°C), so the order within the 20 is uncertain."

def head(f, title, sub, src=SRC):
    h = f.get_figheight()
    f.text(.02, 1-.16/h, title, size=16, weight="bold", va="top"); f.text(.02, 1-.52/h, sub, size=11, color=INK2, va="top")
    f.text(.02, .1/h, src, size=8.5, color=INK2, va="bottom")
def save(f, n): f.savefig(p("plots", "dark" if DARK else "", n)); plt.close(f); print(n)

t = pd.read_csv(p("data/bairros.csv"), encoding="utf-8-sig").set_index("bairro")
hot = t[t.exposure_pct.notna()].nlargest(20, "air"); k = lambda v: f"{v/1000:.1f}k"

def cohorts_counts():
    f, ax = plt.subplots(1, 6, figsize=(14, 8.2), sharey=True, gridspec_kw={"width_ratios": [1.05, 1, 1, 1.25, 1, 1]}); y = np.arange(20)[::-1]
    f.subplots_adjust(left=.13, right=.985, top=.83, bottom=.07, wspace=.12)
    ax[0].plot(hot.air, y, "o", ms=8, color=C[1]); ax[0].set_xlim(hot.air.min()-.06, hot.air.max()+.35)
    for v, yy in zip(hot.air, y): ax[0].text(v+.05, yy, f"{v:.1f}", va="center", size=9.5, color=INK2)
    ax[0].set_title("Heat index, °C", size=11, loc="left"); ax[0].set_yticks(y, hot.index)
    for a, (c, l) in zip(ax[1:], COH.items()):
        a.barh(y, hot[c], color=C[0], height=.68); a.set_xlim(0, hot[c].max()*1.32); a.set_title(f"Aged {l}", size=11, loc="left")
        for v, yy in zip(hot[c], y): a.text(v+hot[c].max()*.03, yy, k(v), va="center", size=9.5, color=INK2)
    for a in ax: a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0)
    head(f, "Who lives in Rio's 20 hottest bairros", f"Residents by age, hottest at the top. Together: {hot.population.sum():,.0f} people, including {hot.n0_4.sum():,.0f} under 5 and {(hot.n60_69+hot.n70).sum():,.0f} aged 60+. Each age column has its own scale.")
    save(f, "1_age_counts_hottest20.png")

def cohorts_share():
    d = hot[list(COH)].div(hot.population, axis=0)*100; d = d.assign(o=d.n60_69+d.n70).sort_values("o")
    city = t[list(COH)].sum()/t.population.sum()*100; names = ["All of Rio"]+list(d.index); y = np.r_[-1.4, np.arange(20)]
    M = np.vstack([city.values, d[list(COH)].values]); f, a = plt.subplots(figsize=(11, 8.4)); f.subplots_adjust(left=.17, right=.98, top=.92, bottom=.07); L = np.zeros(21)
    for j, l in enumerate(COH.values()):
        a.barh(y, M[:, j], left=L, color=C[j], height=.76, edgecolor=BG, lw=1.6)
        for i in range(21): a.text(L[i]+M[i, j]/2, y[i], f"{M[i,j]:.0f}", ha="center", va="center", size=9.5, color=ONFILL)
        a.text(L[-1]+M[-1, j]/2, 20.05, l, ha="center", size=10.5, weight="bold"); L += M[:, j]
    a.set_yticks(y, names); a.get_yticklabels()[0].set_weight("bold"); a.set_xlim(0, 100); a.set_ylim(-2, 20.7); a.set_xticks([]); a.tick_params(length=0); a.spines["bottom"].set_visible(False)
    head(f, "Age mix differs sharply among the hottest bairros", "Percent of residents by age group, 20 hottest bairros, sorted by share aged 60+")
    save(f, "2_age_share_hottest20.png")

g = gpd.read_file(p("raw/bairros.geojson")).to_crs(31983).set_index("nome")[["geometry"]].join(t); H = g.loc[hot.index]; num = {n: i+1 for i, n in enumerate(hot.index)}
def frame(a, zoom=False):
    x0, y0, x1, y1 = (H if zoom else g).total_bounds; m = 1200 if zoom else 500; a.set_xlim(x0-m, x1+m); a.set_ylim(y0-m, y1+m); a.set_aspect("equal"); a.axis("off")

def map_heat():
    f = plt.figure(figsize=(14, 8.6)); a, b = f.add_axes([.01, .30, .60, .55]), f.add_axes([.60, .06, .39, .80])
    cut = np.nanquantile(g.air, [0, .2, .4, .6, .8, 1]); cm, nm = ListedColormap(SEQ), BoundaryNorm(cut, 5)
    for x in (a, b):
        g[g.air.isna()].plot(ax=x, color=ND, edgecolor=BG, lw=.4); g[g.air.notna()].plot("air", ax=x, cmap=cm, norm=nm, edgecolor=BG, lw=.4); H.boundary.plot(ax=x, color=C[1], lw=1.7)
    frame(a); 
    main = H.drop(index=[n for n in H.index if t.region[n] in ("Bangu", "Jacarepaguá", "Ilha do Governador")])
    x0, y0, x1, y1 = main.total_bounds; b.set_xlim(x0-700, x1+700); b.set_ylim(y0-900, y1+900); b.set_aspect("equal"); b.axis("off"); a.add_patch(plt.Rectangle((x0-700, y0-900), x1-x0+1400, y1-y0+1800, fill=False, ec=INK, lw=1))
    for n, r in H.geometry.representative_point().items():
        w = b if n in main.index else a; w.text(r.x, r.y, num[n], ha="center", va="center", size=9.5 if w is b else 8, weight="bold", color=INK, bbox=dict(boxstyle="circle,pad=.18", fc=BG, ec=C[1], lw=1))
    b.set_title("Boxed area", size=11, loc="left", color=INK2)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=SEQ[i], label=f"{cut[i]:.1f}–{cut[i+1]:.1f} °C") for i in range(5)]+[Line2D([], [], color=C[1], lw=2, label="20 hottest"), plt.Rectangle((0, 0), 1, 1, fc=ND, label="no data")], ncol=7, loc="upper left", bbox_to_anchor=(0, 1.1), frameon=False, fontsize=9.5, handlelength=1.1, columnspacing=1)
    L = list(hot.index)
    for c in range(4): f.text(.025+.145*c, .25, "\n".join(f"{num[n]}  {n}" for n in L[c*5:c*5+5]), va="top", size=10, linespacing=1.5)
    head(f, "The hottest air is concentrated in the inner North Zone", "Average daily maximum heat index by bairro, downscaled, split into fifths; numbers rank the 20 hottest"); save(f, "3_map_downscaled_heat.png")

def map_age():
    f, ax = plt.subplots(3, 1, figsize=(10, 16)); f.subplots_adjust(left=.02, right=.98, top=.925, bottom=.03, hspace=.08); pt = g.geometry.representative_point(); K = .022
    for a, (c, l) in zip(ax, [("n0_4", "Under 5"), ("n60_69", "60–69"), ("n70", "70 and over")]):
        g.plot(ax=a, color=LAND, edgecolor=BG, lw=.5); o = g.index.difference(H.index)
        a.scatter(pt[o].x, pt[o].y, s=g[c][o]*K, color=DOT, alpha=.75, lw=.4, ec=BG); a.scatter(pt[H.index].x, pt[H.index].y, s=H[c]*K, color=C[1], alpha=.9, lw=.6, ec=BG); frame(a)
        s = H[c].sum(); a.set_title(f"{l}: {s:,.0f} in the 20 hottest bairros ({s/g[c].sum():.1%} of the city's)", loc="left", size=12.5, weight="bold")
        top = pt[H[c].nlargest(3).index].y.sort_values(ascending=False).index      # labels in the empty corner, north to south
        for i, n in enumerate(top): a.annotate(f"{n} {k(H[c][n])}", (pt[n].x, pt[n].y), xytext=(.03, .93-i*.075), textcoords="axes fraction", size=10.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=.6, relpos=(1, .5)), va="center")
        hs = [Line2D([], [], marker="o", ls="", color=DOT, ms=np.sqrt(v*K), label=f"{v:,}") for v in (1000, 5000, 15000)]
        a.legend(handles=[Line2D([], [], marker="o", ls="", color=C[1], ms=9, label="20 hottest bairros"), Line2D([], [], marker="o", ls="", color=DOT, ms=9, label="other bairros")]+hs, loc="lower right", frameon=False, fontsize=9.5, labelspacing=.8)
    head(f, "Young children and older people in the hottest bairros", "Circle area shows the number of residents in each age group, on the same scale in all three maps"); save(f, "4_map_age_groups.png")

def forecast():
    d = pd.read_csv(p("data/daily.csv"), parse_dates=["date"]).set_index("date"); s = json.load(open(p("data/summary.json"), encoding="utf-8")); j = json.load(open(p("data/cache/forecast.json")))
    F = ds.city(ds.local(exposure_points("data/cache/forecast.json", "points"), use_published=False)); iss = pd.Timestamp(j["issued"]); o = d.loc["2026-12-01":]; fin = o[o.index <= s["era5_through"]]; mod = F[(F.index > s["era5_through"]) & (F.index < iss)]; fc = F[F.index >= iss]
    f, a = plt.subplots(figsize=(11.5, 6)); f.subplots_adjust(left=.06, right=.87, top=.82, bottom=.13); p95 = d.ref_p95.iloc[-1]; med = d.ref_median.iloc[-1]
    a.axvspan(iss-pd.Timedelta("12h"), fc.index[-1]+pd.Timedelta("12h"), color=SHADE, lw=0); X = fc.index[-1]+pd.Timedelta("16h")
    for col, v, n in (("ref_p95", p95, "95th percentile"), ("ref_median", med, "Usual for\nthe date")): a.plot(list(o.index)+[fc.index[-1]], list(o[col])+[v], color=INK2 if "med" in col else C[1], lw=2); a.text(X, v, n, va="center", size=10, color=INK2)
    a.plot(fin.index, fin.pt_himax, color=C[0], lw=2, marker="o", ms=5); m = pd.concat([fin.pt_himax.iloc[-1:], mod, fc]); a.plot(m.index, m, color=C[0], lw=2, ls=(0, (3, 2))); a.plot(mod.index, mod, "o", ms=6, color=C[0]); a.plot(fc.index, fc, "o", ms=7, mfc=BG, mec=C[0], mew=2)
    for x, v in fc.items(): a.text(x, v+1.1, f"{v:.0f}", ha="center", size=10)
    a.text(iss-pd.Timedelta("9h"), 21.4, "Forecast", size=10.5, weight="bold", color=INK2); a.set_ylim(20, 50); a.set_yticks(range(20, 51, 10), [f"{v}°C" for v in range(20, 51, 10)]); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
    tk = pd.date_range("2026-12-01", fc.index[-1], freq="4D"); a.set_xticks(tk, [f"Dec {x.day}" for x in tk])
    over = int((fc > p95).sum()); head(f, (f"Forecast: extreme heat every day through {fc.index[-1]:%b %d}" if over == len(fc) else f"Forecast: extreme heat on {over} of the next {len(fc)} days"), "Daily maximum heat index, city average, downscaled; extreme means above the 95th percentile. Filled points on the dashed line are provisional.", f"ERA5-Land and Open-Meteo forecast, adjusted to HeatReady's downscaled level. Issued {iss:%b %d, %Y}. Percentiles: 2016–2025, ±15 days; held constant beyond Dec 23.")
    save(f, "5_forecast.png"); print(fc.round(1).to_dict(), "p95", p95)

def mortality():
    m = json.load(open(p("data/mortality.json"))); G = ["0-59", "60-79", "80+"]; f, ax = plt.subplots(1, 4, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]}); f.subplots_adjust(left=.05, right=.98, top=.76, bottom=.17, wspace=.22)
    for a, n in zip(ax, G):
        d = m["groups"][n]; x, r, l, h = (np.array(d[c]) for c in ("grid", "rr", "lo", "hi")); u = x <= 44.5; a.fill_between(x[u], l[u], h[u], color=SEQ[0], lw=0); a.plot(x[u], r[u], color=C[0], lw=2); a.axhline(1, color=INK2, lw=1)
        a.set_ylim(.8, 2); a.set_xlim(20, 45); a.set_title(f"Aged {n.replace('-', '–')}", loc="left", size=12, weight="bold"); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0); a.set_xticks([20, 28, 36, 44]); v = d["rr_hi40"]; a.plot(40, v[0], "o", color=C[1], ms=8); a.annotate(f"+{(v[0]-1)*100:.0f}% at 40°C", (40, v[0]), xytext=(-8, 26), textcoords="offset points", ha="right", size=10.5); a.set_xlabel("Daily max heat index, °C")
    ax[0].set_ylabel("Relative risk of death"); b = ax[3]; y = [2, 1, 0]
    for yy, n in zip(y, G): e = m["groups"][n]["extreme_heat_deaths_per_year"]; b.plot(e[1:], [yy, yy], color=C[0], lw=2); b.plot(e[0], yy, "o", ms=9, color=C[0]); b.text(e[0], yy+.16, f"{e[0]}", ha="center", size=11, weight="bold")
    b.set_yticks(y, [n.replace("-", "–") for n in G]); b.set_ylim(-.5, 2.6); b.set_xlim(0, 340); b.tick_params(length=0); b.grid(axis="x", color=GRID); b.set_axisbelow(True); b.set_title("Deaths a year linked\nto extreme heat", loc="left", size=12, weight="bold"); b.set_xlabel("Estimate and 95% interval")
    e = m["groups"]["all"]["extreme_heat_deaths_per_year"]; head(f, "Heat raises the risk of death at every age, most of all after 80", f"Rio residents, natural causes, 2016–2025 (Mar 2020–Mar 2022 left out). Effects add up over 8 days. All ages: about {e[0]} deaths a year ({e[1]}–{e[2]}).", f"Deaths: SIM/DATASUS. Heat: city average of downscaled heat index, estimated from ERA5-Land. Extreme heat = days above the 95th percentile ({m['p95']:.1f}°C). Risk is relative to a {m['reference']:.0f}°C day. Shading: 95% interval.\nCitywide; the public records do not give bairro of residence.")
    save(f, "6_heat_deaths_by_age.png")

if __name__ == "__main__":
    for fn in (cohorts_counts, cohorts_share, map_heat, map_age, forecast, mortality): fn()
