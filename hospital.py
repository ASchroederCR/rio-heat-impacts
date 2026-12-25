"""Heat and urgent public-hospital (SUS) admissions of Rio residents, 2016-2025.
Same distributed-lag model as mortality.py, plus terms for holidays and the 1st of the month (date heaping).
Writes data/hospital.json and data/hospital_regions.csv (aggregates only)."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import downscale as ds
from mortality import Model, exposure, COVID
from process_data import p

AGES = {"0-4": (0, 4), "5-59": (5, 59), "60-79": (60, 79), "80+": (80, 200)}
CAUSES = {"Kidney and urinary": lambda c: c.between("N00", "N39"), "Dehydration and gut infection": lambda c: c.between("A00", "A09") | (c == "E86"),
          "Diabetes": lambda c: c.between("E10", "E14"), "Heart and circulation": lambda c: c.str[0] == "I", "Respiratory": lambda c: c.str[0] == "J",
          "Skin infection": lambda c: c.between("L00", "L08"), "Appendicitis (control)": lambda c: c.between("K35", "K37")}
NAT = list("ABCDEGHIJKLMNR")       # natural causes; mental health (F), pregnancy, injury, contact codes left out
CAUSE_REF = 29.0                   # comparison day for the by-cause results; other results use the minimum-mortality value
MAX_PER_ADDRESS = 15               # postcodes above this look like institutional or placeholder addresses


def calendar(ix):
    e = {2016: "03-27", 2017: "04-16", 2018: "04-01", 2019: "04-21", 2020: "04-12", 2021: "04-04", 2022: "04-17", 2023: "04-09", 2024: "03-31", 2025: "04-20"}
    h = {pd.Timestamp(f"{y}-{md}") for y in e for md in "01-01 01-20 04-21 04-23 05-01 09-07 10-12 11-02 11-15 11-20 12-24 12-25 12-31".split()}
    for y, md in e.items(): h |= {pd.Timestamp(f"{y}-{md}") + pd.Timedelta(days=k) for k in (-48, -47, -46, -2, 60)}
    return np.column_stack([ix.isin(list(h)), ix.day == 1]).astype(float)


def load():
    d = pd.read_parquet(p("data/cache/adm.parquet")); d = d[d.date.between("2016-01-01", "2025-12-31")]
    m = pd.read_parquet(p("data/cache/cep_bairro.parquet")); d = d.join(m, on="CEP")
    n = d.groupby("CEP").size(); a = d.groupby("CEP").addresses.first(); bad = n.index[(n > 500) & (n / a > MAX_PER_ADDRESS)]
    d["bairro"] = d.nome.where((d.share >= .5) & ~d.CEP.isin(bad)); d["nat"] = d.icd.str[0].isin(NAT)
    return d, len(bad)


def job(a):
    lab, y, x, kw, ref, pts = a; m = Model(y, x, extra=calendar(x.index), **kw); o = {"n_per_day": round(float(y.values[m.keep].mean()), 1), "dispersion": round(float(m.disp), 2)}
    for k, v in pts.items(): o[k] = [round(float(z[0]), 4) for z in m.rr(v, ref)]
    if "grid" in lab:
        g = np.linspace(np.percentile(x, 1), 44.5, 50); r = m.rr(g, ref); o["grid"] = g.round(2).tolist(); o["rr"], o["lo"], o["hi"] = (z.round(4).tolist() for z in r)
    if "att" in lab: yrs = m.keep.sum()/365.25; o["extreme_per_year"] = [round(z/yrs) for z in m.attributable(ref, pts["p95"])]; o["per_year"] = round(m.y.values[m.keep].sum()/yrs)
    return o


def main():
    d, nbad = load(); E = exposure().loc["2016":"2025"]; L = ds.local().loc[E.index]; x = ds.city(L); ix = x.index
    mort = json.load(open(p("data/mortality.json"))); ref = mort["reference"]
    c = lambda q: q.groupby("date").size().reindex(ix, fill_value=0)
    pts = {"p95": float(np.percentile(x, 95)), "hi40": 40.0}; u = d[d.urgent & d.nat]; J = {}
    add = lambda sec, k, y, ex=x, kw={}, rf=ref, pt=pts, fl="": J.__setitem__((sec, k), (fl, y, ex, kw, rf, pt))
    add("age", "all", c(u), fl="grid att")
    for g, (a, b) in AGES.items(): add("age", g, c(u[u.age.between(a, b)]), fl="grid att")
    for k, f in CAUSES.items(): add("cause", k, c(u[f(u.icd)]), rf=CAUSE_REF, fl="att")
    add("cause", "Scheduled admissions (control)", c(d[~d.urgent & d.nat]), rf=CAUSE_REF, fl="att")
    for lab, kw in [("lag 0-3", {"L": 3}), ("lag 0-14", {"L": 14}), ("time df 5/yr", {"dfyr": 5}), ("time df 10/yr", {"dfyr": 10}), ("COVID period kept", {"drop": []}), ("without 2023, the hottest year", {"drop": COVID+[("2023-01-01", "2023-12-31")]})]:
        add("sens", lab, c(u), kw=kw)
        add("sens 80+", lab, c(u[u.age >= 80]), kw=kw); add("sens dehydration/gut", lab, c(u[CAUSES["Dehydration and gut infection"](u.icd)]), kw=kw)
    pr = (x < ref).mean()*100
    for lab, e in (("ERA5-Land, not downscaled", E.himax), ("mean temperature", E.tmean), ("mean heat index", E.himean)): add("sens", lab, c(u), ex=e, rf=float(np.percentile(e, pr)), pt={"hi40": float(np.percentile(e, (x < 40).mean()*100))})
    add("sens", "placebo (heat 3 weeks later)", c(u), ex=x.shift(-21).ffill())
    add("sens 80+", "placebo (heat 3 weeks later)", c(u[u.age >= 80]), ex=x.shift(-21).ffill())
    add("sens dehydration/gut", "placebo (heat 3 weeks later)", c(u[CAUSES["Dehydration and gut infection"](u.icd)]), ex=x.shift(-21).ffill())
    # where: strata of bairros, then planning regions
    t = pd.read_csv(p("data/bairros.csv"), encoding="utf-8-sig").set_index("bairro"); u = u.join(t[["region"]], on="bairro"); v = t[t.exposure_pct.notna()]
    def thirds(s): s = s.dropna(); o = s.sort_values().index; w = v.population[o].cumsum()/v.population.sum(); return {"low": o[w <= 1/3], "mid": o[(w > 1/3) & (w <= 2/3)], "high": o[w > 2/3]}
    for nme, col in (("Downscaled heat", "air"), ("Income", "income")):
        for k, B in thirds(v[col]).items(): add("strata", f"{nme}|{k}", c(u[u.bairro.isin(B)]), ex=ds.city(L[[b for b in B if b in L]], t.population))
    for r in sorted(t.region.unique()): add("region", r, c(u[u.region == r]), ex=ds.city(L[[b for b in t.index[t.region == r] if b in L]], t.population))
    with ProcessPoolExecutor(5) as ex: res = dict(zip(J, ex.map(job, J.values())))
    R = {"reference": ref, "cause_reference": CAUSE_REF, "p95": pts["p95"], "excluded_postcodes": nbad, "share_placed": round(float(u.bairro.notna().mean()), 3)}
    for (s, k), o in res.items(): R.setdefault(s, {})[k] = o
    # descriptive: observed / expected by heat band (expected = same weekday, +-28 days, other days)
    y = c(u).astype(float); keep = ~((ix >= COVID[0][0]) & (ix <= COVID[0][1])) & (ix.day != 1) & (calendar(ix)[:, 0] == 0); yy = y.where(keep)
    exp = sum(yy.shift(7*k).fillna(0) for k in range(-4, 5) if k)/sum(yy.shift(7*k).notna().astype(float) for k in range(-4, 5) if k); q = (yy/exp).replace(np.inf, np.nan)
    band = pd.cut(x, [0, 24, 28, 32, 36, 40, 60], labels=["<24", "24–28", "28–32", "32–36", "36–40", "40+"]); g = q.groupby(band, observed=True)
    R["bands"] = {k: [round(m, 4), round(1.96*s/np.sqrt(n), 4), int(n)] for k, m, s, n in zip(g.mean().index, g.mean(), g.std(), g.count())}
    xe = x - sum(x.shift(7*k) for k in range(-4, 5) if k)/8; ok = q.notna() & xe.notna()
    R["correlation"] = {"raw_spearman": round(float(x[keep].corr(y[keep], "spearman")), 3), "season_and_weekday_adjusted": round(float(xe[ok].corr(q[ok], "spearman")), 3), "days": int(ok.sum())}
    # regions: random-effects pooling and shrinkage
    f = pd.DataFrame({k: o["hi40"] for k, o in R["region"].items()}, index=["rr", "lo", "hi"]).T; b, se = np.log(f.rr), (np.log(f.hi)-np.log(f.lo))/3.92; w = 1/se**2; mu = (w*b).sum()/w.sum(); Q = (w*(b-mu)**2).sum(); k = len(f)
    tau = max(0, (Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); w2 = 1/(se**2+tau); mu2 = (w2*b).sum()/w2.sum(); f["shrunk"] = np.exp((b/se**2 + (mu2/tau if tau else 0))/(1/se**2 + (1/tau if tau else 0))) if tau else np.exp(mu2)
    f["n_per_day"] = [R["region"][r]["n_per_day"] for r in f.index]; R["region_pool"] = {"rr": round(float(np.exp(mu2)), 3), "I2": round(float(max(0, (Q-k+1)/Q)), 3), "Q": round(float(Q), 1), "k": k}
    f.round(4).to_csv(p("data/hospital_regions.csv"), encoding="utf-8-sig", index_label="region")
    # age-standardised yearly rate by bairro, 2022-04..2025 (weights = whole city)
    w = u[(u.date >= "2022-04-01") & u.bairro.notna()]; H = {"n0_4": (0, 4), "n5_14": (5, 14), "n15_59": (15, 59), "n60_69": (60, 69), "n70": (70, 200)}; Y = 3.75
    W = t[list(H)].sum()/t.population.sum(); t["adm"] = w.groupby("bairro").size().reindex(t.index).fillna(0)/Y
    t["asr"] = sum(W[c_]*(w[w.age.between(*ab)].groupby("bairro").size().reindex(t.index).fillna(0)/Y/t[c_]) for c_, ab in H.items())*1000
    t.loc[t.exposure_pct.isna(), "asr"] = np.nan; t[["region", "population", "adm", "asr"]].round(2).to_csv(p("data/hospital_bairros.csv"), encoding="utf-8-sig")
    R["rate_corr"] = {k: round(float(t.asr.corr(t[k], "spearman")), 2) for k in ("air", "lst", "income", "favela_share", "share60")}
    json.dump(R, open(p("data/hospital.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False); return R, f, t


if __name__ == "__main__":
    R, f, t = main()
    for s in ("age", "cause", "sens", "sens 80+", "sens dehydration/gut", "strata"):
        print("--", s); [print(f"{k:34s}", {a: b for a, b in o.items() if a not in ("grid", "rr", "lo", "hi")}) for k, o in R[s].items()]
    print({k: R[k] for k in ("bands", "correlation", "region_pool", "rate_corr", "excluded_postcodes", "share_placed")}); print(f.round(3).to_string()); print(t.asr.describe().round(1).to_dict(), t.asr.nlargest(6).round(1).to_dict(), t.asr.nsmallest(4).round(1).to_dict())
