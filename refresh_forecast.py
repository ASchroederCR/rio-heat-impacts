"""Refresh the forecast chart: plots/5_forecast.png, plots/dark/5_forecast.png and data/forecast.csv.

Runs daily on GitHub (.github/workflows/forecast.yml). Needs only numpy, pandas and matplotlib, public
Open-Meteo data, and data/forecast_bridge.json (made by `python downscale.py --bridge`), so no HeatReady key.
Stops without changing anything if the data is incomplete or implausible.
"""
import json, os, sys, time, urllib.parse, urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import font_manager
from heatindex import heat_index_f, f2c
from figtext import fill

BASE = os.path.dirname(os.path.abspath(__file__)); p = lambda *a: os.path.join(BASE, *a)
BACK, AHEAD, TZ = 23, 7, "America/Sao_Paulo"      # days shown before today; forecast days including today
THEMES = {"": ("white", "#666666", "#191919", "#e2e2de", "#257de0", "#f47230", "#f4f4f1"),
          "dark": ("#191919", "#9c9c9c", "#efefef", "#333333", "#338ced", "#e76624", "#262626")}


def get(url, q):
    for k in range(4):
        try:
            with urllib.request.urlopen(url + "?" + urllib.parse.urlencode(q), timeout=60) as r: return json.load(r)["hourly"]
        except Exception as e:
            if k == 3: raise
            print("retrying after", e); time.sleep(15*(k+1))


def daily_max(h):
    d = pd.DataFrame({k: h[k] for k in ("time", "temperature_2m", "relative_humidity_2m")}).dropna()
    hi = pd.Series(f2c(heat_index_f(d.temperature_2m.astype(float).values, d.relative_humidity_2m.astype(float).values)), index=pd.to_datetime(d.time).dt.normalize().values)
    g = hi.groupby(level=0); return g.max()[g.size() == 24]


def city_series(P, B):
    """City-average downscaled daily maximum from the four points; same design as downscale.py."""
    P = P[B["points_order"]]; m = P.mean(axis=1)
    X = np.column_stack([np.ones(len(P)), m, (m-32).clip(lower=0)] + [(P[c]-m).clip(*B["limits"][c]) for c in P.columns[:3]])
    return pd.Series(X @ np.array(B["coef"]), index=P.index)


def load(today):
    B = json.load(open(p("data/forecast_bridge.json"), encoding="utf-8")); era, fc = {}, {}
    for n, (lat, lon) in B["points"].items():
        q = {"latitude": lat, "longitude": lon, "hourly": "temperature_2m,relative_humidity_2m", "timezone": TZ}
        era[n] = daily_max(get("https://archive-api.open-meteo.com/v1/archive", {**q, "models": "era5_land", "start_date": str((today-pd.Timedelta(days=BACK)).date()), "end_date": str((today-pd.Timedelta(days=1)).date())}))
        fc[n] = daily_max(get("https://api.open-meteo.com/v1/forecast", {**q, "past_days": 14, "forecast_days": AHEAD}))
    E, F = pd.DataFrame(era).dropna(), pd.DataFrame(fc).dropna()
    s = pd.concat([E, F[~F.index.isin(E.index)]]).sort_index(); d = pd.DataFrame({"himax": city_series(s, B)})
    d["kind"] = np.where(d.index >= today, "forecast", np.where(d.index.isin(E.index), "observed", "provisional"))
    pub = pd.Series(B["published"]); pub.index = pd.to_datetime(pub.index); hit = d.index.intersection(pub.index); d.loc[hit, "himax"] = pub[hit]
    c = pd.DataFrame(B["climate"], columns=["doy", "median", "p95"]).set_index("doy"); doy = d.index.dayofyear
    d["usual"], d["p95"] = c["median"].reindex(doy).values, c["p95"].reindex(doy).values
    want = pd.date_range(today-pd.Timedelta(days=BACK), periods=BACK+AHEAD); miss = want.difference(d.index)
    if len(miss): sys.exit(f"incomplete data, chart left as it was. Missing: {[str(x.date()) for x in miss]}")
    if not d.himax.between(5, 65).all(): sys.exit("implausible heat index, chart left as it was")
    return d.loc[want]


def draw(d, today, theme):
    BG, INK2, INK, GRID, C0, C1, SHADE = THEMES[theme]
    plt.rcParams.update({"font.family": ["Roboto", "DejaVu Sans"], "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170, "figure.facecolor": BG, "axes.facecolor": BG})
    fc, ob, pr = (d[d.kind == k] for k in ("forecast", "observed", "provisional")); D = pd.Timedelta; last = d.index[-1]
    f, a = plt.subplots(figsize=(11.5, 6)); f.subplots_adjust(left=.06, right=.87, top=.82, bottom=.13)
    a.axvspan(today-D("12h"), last+D("12h"), color=SHADE, lw=0)
    for col, n, c in (("p95", "95th percentile", C1), ("usual", "Usual for\nthe date", INK2)):
        a.plot(d.index, d[col], color=c, lw=2); a.text(last+D("16h"), d[col].iloc[-1], n, va="center", size=10, color=INK2)
    a.plot(d.index[d.kind.eq("observed")], ob.himax, color=C0, lw=2, marker="o", ms=5)
    m = pd.concat([ob.iloc[-1:], pr, fc]).himax; a.plot(m.index, m, color=C0, lw=2, ls=(0, (3, 2))); a.plot(pr.index, pr.himax, "o", ms=6, color=C0); a.plot(fc.index, fc.himax, "o", ms=7, mfc=BG, mec=C0, mew=2)
    for x, v in fc.himax.items(): a.text(x, v+1.1, f"{v:.0f}", ha="center", size=10)
    lo, hi = min(20, 5*np.floor(d.himax.min()/5)), max(50, 10*np.ceil((d.himax.max()+2)/10)); a.set_ylim(lo, hi); tk = np.arange(10*np.ceil(lo/10), hi+1, 10); a.set_yticks(tk, [f"{v:.0f}°C" for v in tk])
    a.text(today-D("9h"), lo+1.4, "Forecast", size=10.5, weight="bold", color=INK2); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
    tk = d.index[::4]; a.set_xticks(tk, [f"{x:%b} {x.day}" for x in tk]); over = int((fc.himax > fc.p95).sum()); dt = lambda x: f"{x:%b} {x.day}"
    t = f"Forecast: extreme heat every day through {dt(last)}" if over == len(fc) else f"Forecast: no extreme heat through {dt(last)}" if over == 0 else f"Forecast: extreme heat on {over} of the next {len(fc)} days"
    f.text(.02, 1-.16/6, t, size=16, weight="bold", va="top")
    fill(f, .02, 1-.52/6, "Daily maximum heat index, city average, downscaled; extreme means above the 95th percentile. Filled points on the dashed line are provisional.", size=11, color=INK2, va="top")
    fill(f, .02, .1/6, f"ERA5-Land and Open-Meteo forecast, adjusted to HeatReady's downscaled level. Issued {dt(today)}, {today.year}. Percentiles: 2016–2025, ±15 days around each date.", size=8.5, color=INK2, va="bottom")
    f.savefig(p("plots", theme, "5_forecast.png")); plt.close(f); return t


if __name__ == "__main__":
    today = pd.Timestamp(datetime.now(ZoneInfo(TZ)).date()); d = load(today)
    for w in (400, 700): font_manager.fontManager.addfont(p("fonts", f"Roboto-{w}.ttf"))
    os.makedirs(p("plots", "dark"), exist_ok=True)
    for th in THEMES: t = draw(d, today, th)
    d.round(2).to_csv(p("data/forecast.csv"), index_label="date"); print(today.date(), t); print(d[d.kind == "forecast"].round(1).to_string())
