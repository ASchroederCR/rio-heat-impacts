"""Score heat exposure and social vulnerability for Rio's 167 bairros.

Reads data/cache/ and raw/; writes data/bairros.csv, data/daily.csv, data/summary.json, data/rio.js.
Heat is HeatReady's downscaled daily maximum heat index (downscale.py). Run with .venv/Scripts/python.
"""
import json, os
import geopandas as gpd, numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
p = lambda *a: os.path.join(BASE, *a)
MIN_POP = 2000        # smaller bairros are shown but not ranked
MIN_AGE_COVERAGE = .7 # drops Gericino (prison complex; ages published for 13% of residents)
TOP_N = 20
N_SIM = 4000
COHORTS = {"n0_4": ["V01031"], "n5_14": ["V01032", "V01033"], "n60_69": ["V01040"], "n70": ["V01041"],
           "n15_59": ["V01034", "V01035", "V01036", "V01037", "V01038", "V01039"]}


def heat_index_f(t, r):
    """Same Rothfusz/NWS steps the HeatReady docs describe. t in C, r in %."""
    T = t * 1.8 + 32
    H = (-42.379 + 2.04901523*T + 10.14333127*r - .22475541*T*r - .00683783*T*T - .05481717*r*r
         + .00122874*T*T*r + .00085282*T*r*r - .00000199*T*T*r*r)
    H = np.where((r < 13) & (T >= 80) & (T <= 112), H - ((13-r)/4)*np.sqrt(np.clip((17-abs(T-95))/17, 0, None)), H)
    H = np.where((r > 85) & (T >= 80) & (T <= 87), H + ((r-85)/10)*((87-T)/5), H)
    return np.where(H < 80, .5*(T + 61 + (T-68)*1.2 + r*.094), H)


f2c = lambda f: (f - 32) / 1.8


# ---------- census sectors -> 167 bairros ----------
def census():
    b = gpd.read_file(p("raw/bairros.geojson")).to_crs(31983)[["nome", "rp", "geometry"]]
    s = gpd.read_file(p("raw/setores/rio.gpkg")).to_crs(31983)[["CD_SETOR", "CD_FCU", "v0001", "geometry"]]
    s = s.dissolve("CD_SETOR", aggfunc="first").reset_index()     # multi-part sectors repeat
    num = lambda c: pd.to_numeric(c.str.replace(",", "."), errors="coerce")
    d = pd.read_csv(p("raw/setores/demo_rio.csv"), sep=";", encoding="latin1", dtype=str)
    r = pd.read_csv(p("raw/setores/renda_rio.csv"), sep=";", encoding="latin1", dtype=str)
    d = d.rename(columns={"CD_setor": "CD_SETOR"})
    ages = [f"V010{i}" for i in range(31, 42)]
    for c in ages: d[c] = num(d[c])
    for c in ["V06001", "V06004"]: r[c] = num(r[c])
    s = s.merge(d[["CD_SETOR"] + ages], "left").merge(r[["CD_SETOR", "V06001", "V06004"]], "left")
    s["favela"] = s.CD_FCU.fillna(".").str.len().gt(3)
    # sectors >=90% inside one bairro go there whole; the rest are split by area
    s["a"] = s.area
    i = gpd.overlay(s, b, how="intersection")
    i["f"] = i.area / i.a
    best = i.groupby("CD_SETOR").f.transform("max")
    i = i[(best < .9) | (i.f == best)].copy()
    i["w"] = i.f / i.groupby("CD_SETOR").f.transform("sum")
    i["pop"] = i.v0001 * i.w
    known = i[ages].notna().all(axis=1)
    i["age_n"] = i[ages].sum(axis=1).where(known, 0) * i.w
    i["n60"] = (i.V01040 + i.V01041).where(known, 0) * i.w
    i["n04"] = i.V01031.where(known, 0) * i.w
    i["heads"] = i.V06001.where(i.V06004.notna(), 0) * i.w
    i["inc"] = i.heads * i.V06004.fillna(0)
    i["fpop"] = i["pop"] * i.favela
    g = i.groupby("nome")[["pop", "age_n", "n60", "n04", "heads", "inc", "fpop"]].sum()
    out = pd.DataFrame({"population": g["pop"], "share60": g.n60/g.age_n, "share04": g.n04/g.age_n,
                        "income": g.inc/g.heads, "favela_share": g.fpop/g["pop"],
                        "age_coverage": g.age_n/g["pop"]})
    # five age cohorts, scaled so suppressed sectors do not shrink the bairro total
    for name, cols in COHORTS.items():
        i["c"] = i[cols].sum(axis=1).where(known, 0) * i.w
        out[name] = i.groupby("nome").c.sum() / g.age_n * g["pop"]
    assert abs(out.population.sum() - s.v0001.sum()) < 1, "population lost in the overlay"
    return b.set_index("nome"), out


# ---------- two priority profiles with weight / method uncertainty ----------
def ranking(t):
    """Old age and low income pull in opposite directions in Rio (rho about -0.75), so one
    composite cancels them out. Each profile is heat x one kind of vulnerability instead."""
    r = t[(t.population >= MIN_POP) & (t.age_coverage >= MIN_AGE_COVERAGE) & t.air.notna()]
    raw = pd.DataFrame({"heat": r.air, "older": r.share60, "income_low": -np.log(r.income), "favela": r.favela_share})
    pct, mm = raw.rank(pct=True), (raw - raw.min()) / (raw.max() - raw.min())
    ground = r.lst.rank(pct=True)
    out = pd.DataFrame({"exposure_pct": pct.heat*100}, index=r.index)
    for prof in ("lowincome", "older"):
        def score(x, w, geo):
            v = x.older if prof == "older" else w*x.income_low + (1-w)*x.favela
            return np.sqrt(x.heat.clip(lower=.001)*v.clip(lower=.001)) if geo else (x.heat + v)/2
        rng, R = np.random.default_rng(42), []
        for _ in range(N_SIM):
            x = (pct if rng.random() < .5 else mm).copy()
            m = rng.uniform(0, .5)                       # let satellite surface temperature in, up to half
            x["heat"] = (1-m)*x.heat + m*ground
            R.append(score(x, rng.uniform(.25, .75), rng.random() < .5).rank(ascending=False).values)
        R = np.array(R)
        med = np.median(R, axis=0)
        out[prof] = 100*(1 - (med - 1)/(len(r) - 1))         # 100 = top of the ranking
        out[prof+"_rank"] = med
        out[prof+"_lo"], out[prof+"_hi"] = np.percentile(R, [5, 95], axis=0)
        out[prof+"_freq"] = (R <= TOP_N).mean(axis=0)
    # how much of the hottest-20 list survives the downscaling model's own stated error (independent by bairro)
    rng = np.random.default_rng(1); top = set(r.air.nlargest(TOP_N).index); q = raw.corr("spearman")
    keep = [len(top & set((r.air + rng.normal(0, r.air_ci/1.96)).nlargest(TOP_N).index)) for _ in range(1000)]
    return out, q, float(np.mean(keep))


# ---------- hazard over time ----------
def hourly_levels():
    """Days meeting the city's NC criteria (hours/day above 36/40/44 C heat index), per reference point."""
    frames = []
    for name, d in json.load(open(p("data/cache/hourly.json"))).items():
        prov = d.pop("provisional_from")
        d = pd.DataFrame(d); d["time"] = pd.to_datetime(d.time)
        d["hi"] = f2c(heat_index_f(d.temperature_2m, d.relative_humidity_2m))
        # calendar day here, since the protocol says "hours per day"
        g = d.groupby(d.time.dt.strftime("%Y-%m-%d"))
        x = g.hi.agg(himax="max", n="count", h36=lambda v: (v > 36).sum(), h40=lambda v: (v > 40).sum(), h44=lambda v: (v > 44).sum())
        x = x[x.n == 24]
        x["provisional"] = x.index >= (prov or "9999")[:10]
        ok = x.h36 >= 4
        run = ok.groupby((~ok).cumsum()).transform("sum").where(ok, 0)
        x["level"] = np.select([(x.h44 >= 2) & (run >= 3), (x.h40 >= 4) & (run >= 3), ok & (run >= 3), ok], [5, 4, 3, 2], 1)
        frames.append(x.assign(point=name))
    return pd.concat(frames)


def main():
    h = pd.DataFrame(json.load(open(p("data/cache/heat.json"), encoding="utf-8")))
    v = pd.DataFrame(json.load(open(p("data/cache/vuln.json"), encoding="utf-8"))["vulnerability"]).set_index("name")
    geo, cen = census()
    assert set(geo.index) == set(cen.index) == set(v.index) == set(h.name)
    t = cen.join(v[["lst_warm_season_mean_c", "canopy_frac_over_3m", "wc_built_frac", "health_facility_count"]])
    t = t.rename(columns={"lst_warm_season_mean_c": "lst", "canopy_frac_over_3m": "canopy", "wc_built_frac": "built"})
    import downscale as ds
    pub = ds.published(); L = ds.local()
    t["air"], t["air_ci"] = pub["himax"].mean(), pub["ci"].median()
    t["region"] = geo.rp
    rk, corr, survive = ranking(t)
    t = t.join(rk)

    # daily city series, weighted by census population
    h["w"] = h.name.map(t.population)
    wm = lambda c: (h[c]*h.w).groupby(h.date).sum() / h.w.groupby(h.date).sum()
    d = pd.DataFrame({c: wm(c) for c in ["day_t2m_max", "nighttime_t2m_min"]})
    cityhi = ds.city(L, t.population); L.index = cityhi.index = L.index.strftime("%Y-%m-%d"); wt = t.population[L.columns]
    for k in (36, 40, 44): d[f"pop_over{k}"] = ((L > k)*wt).sum(axis=1).div(wt.sum()).reindex(d.index)
    d["provisional"] = h.groupby("date").data_source.first() != "era5"

    lv = hourly_levels()
    lv["md"] = lv.index.str[5:]; lv["yr"] = lv.index.str[:4].astype(int)
    d["level"] = lv.groupby(level=0)["level"].max().reindex(d.index)
    era = lv[~lv.provisional]
    last = era.index.max()
    s = era[(era.md >= "09-01") & (era.md <= last[5:])]
    # Baseline: city-average downscaled daily maxima within +-15 days, 2016-2025 (estimated, see downscale.py).
    # The API's own ref_* columns are not used: they pool hourly values (not daily maxima) and for
    # this project sit about 2.5-3 C above ERA5-Land at most points. See README.
    pts = []
    z0 = pd.DataFrame({"himax": cityhi}); z0["md"], z0["yr"] = z0.index.str[5:], z0.index.str[:4].astype(int)
    for g in [z0]:
        ref = g[g.yr < 2026]; doy = pd.to_datetime(ref.index).dayofyear.values
        for day, row in g[(g.yr == 2026) & (g.md >= "09-01")].iterrows():
            gap = abs(doy - pd.Timestamp(day).dayofyear); z = ref.himax.values[np.minimum(gap, 365-gap) <= 15]
            pts.append((day, row.himax, (z < row.himax).mean(), np.median(z), np.quantile(z, .95)))
    pc = pd.DataFrame(pts, columns=["date", "pt_himax", "hi_pctile", "ref_median", "ref_p95"]).groupby("date").mean().reindex(d.index)
    d = d.join(pc)
    fin = d.index <= last
    by_year = s.groupby(["yr", "point"]).agg(d36=("h36", lambda x: (x >= 4).sum()), d40=("h40", lambda x: (x >= 4).sum()),
                                             mean_max=("himax", "mean")).groupby("yr").mean().round(2)
    robust = {k: t[t[k+"_freq"] >= .8].sort_values(k+"_rank") for k in ("lowincome", "older")}
    hot = t[t.exposure_pct.notna()].nlargest(TOP_N, "air"); old = t[t.exposure_pct.notna()].nlargest(TOP_N, "lst")
    summary = {
        "date_range": [d.index.min(), d.index.max()], "era5_through": last, "population": round(t.population.sum()),
        "bairros": len(t), "ranked": int(t.exposure_pct.notna().sum()), "top_n": TOP_N,
        "robust": {k: {"bairros": x.index.tolist(), "pop": round(x.population.sum()), "older": round((x.population*x.share60).sum())} for k, x in robust.items()},
        "hottest20": {"bairros": hot.index.tolist(), "also_top20_by_surface": len(set(hot.index) & set(old.index)), "survive_model_error": round(survive, 1), "n": len(hot), "pop": round(hot.population.sum()), "favela_pop": round((hot.population*hot.favela_share).sum())},
        "pop_60plus": round((t.population*t.share60).sum()),
        "favela_pop": round((t.population*t.favela_share).sum()),
        "distinct_air_series": int(h.pivot(index="name", columns="date", values="day_t2m_max").round(3).drop_duplicates().shape[0]),
        "days": len(d), "days_over_p95": int((d.hi_pctile[fin] > .95).sum()), "days_final": int(fin.sum()),
        "monthly_anomaly_c": (d.pt_himax - d.ref_median)[fin].groupby(d.index[fin].str[:7]).mean().round(2).to_dict(),
        "season_by_year": by_year.reset_index().to_dict("records"),
        "level_days": {k: int(x) for k, x in d.level.value_counts().sort_index().items()},
        "factor_correlation": corr.round(2).to_dict(), "age_coverage_min": round(t.age_coverage.min(), 3)}
    t.sort_values("lowincome_rank").round(4).to_csv(p("data/bairros.csv"), encoding="utf-8-sig", index_label="bairro")
    d.round(3).to_csv(p("data/daily.csv"))
    if os.path.exists(p("data/mortality.json")):
        m = json.load(open(p("data/mortality.json")))["groups"]
        summary["extreme_heat_deaths_per_year"] = {g: v["extreme_heat_deaths_per_year"] for g, v in m.items()}
        summary["risk_at_40c"] = {g: v["rr_hi40"] for g, v in m.items()}
    json.dump(summary, open(p("data/summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # page bundle: plain JS so index.html opens without a server
    g = geo.copy(); g["geometry"] = g.simplify(25); x0, y0, x1, y1 = g.total_bounds; k = 1000/(x1-x0)
    ring = lambda q: "M" + "L".join(f"{(x-x0)*k:.1f},{(y1-y)*k:.1f}" for x, y in q.exterior.coords) + "Z"
    paths = {n: "".join(ring(q) for q in (m.geoms if m.geom_type == "MultiPolygon" else [m])) for n, m in g.geometry.items()}
    rec = [{"name": n, "path": paths[n], **{c: (None if pd.isna(x) else x if isinstance(x, str) else round(float(x), 4)) for c, x in r.items()}} for n, r in t.iterrows()]
    days = json.loads(d.round(3).reset_index(names="date").to_json(orient="records"))
    with open(p("data/rio.js"), "w", encoding="utf-8") as f:
        f.write("window.RIO=" + json.dumps({"height": round((y1-y0)*k), "bairros": rec, "days": days, "summary": summary}, ensure_ascii=False, separators=(",", ":")) + ";")
    return t, d, summary


if __name__ == "__main__":
    t, d, s = main()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(json.dumps(s, ensure_ascii=False, indent=1)[:4200])
    for k in ("lowincome", "older"):
        print(t.sort_values(k+"_rank")[["population", "air", "lst", "share60", "income", "favela_share", k+"_rank", k+"_lo", k+"_hi", k+"_freq"]].head(24).round(2).to_string())
    print(d.tail(12).round(2).to_string())
