"""Heat and daily deaths among Rio residents, 2016-2025 (SIM/DATASUS), by age group.
Quasi-Poisson distributed-lag model; writes data/mortality.json and data/deaths_daily.csv (counts only)."""
import json, os
import numpy as np, pandas as pd, statsmodels.api as sm
from patsy import dmatrix
import warnings
from statsmodels.tools.sm_exceptions import SingularMatrixWarning
# time-spline columns inside the excluded COVID window are not identified; the heat terms are
warnings.filterwarnings("ignore", category=SingularMatrixWarning)
from process_data import p, f2c, heat_index_f

GROUPS = {"0-59": (0, 59), "60-79": (60, 79), "80+": (80, 200)}
COVID = [("2020-03-01", "2022-03-31")]
NSIM, SEED = 2000, 7
REF = 29.0      # comparison day (C heat index) for every deaths and admissions result


def deaths():
    out = p("data/deaths_daily.csv")
    if os.path.exists(out): return pd.read_csv(out, index_col=0, parse_dates=True)
    from dbc import read_dbc
    fr = []
    for y in range(2016, 2026):
        d = read_dbc(p(f"raw/sim/DORJ{y}.dbc"), ["DTOBITO", "IDADE", "CODMUNRES", "CAUSABAS"])
        fr.append(d[d.CODMUNRES.str[:6] == "330455"])
    d = pd.concat(fr)
    d["date"] = pd.to_datetime(d.DTOBITO, format="%d%m%Y", errors="coerce")
    u, n = d.IDADE.str[:1], pd.to_numeric(d.IDADE.str[1:], errors="coerce")
    d["age"] = np.where(u == "5", 100 + n, np.where(u == "4", n, np.where(u.isin(["0", "1", "2", "3"]), 0, np.nan)))
    nat = d.CAUSABAS.str[:1].isin(list("ABCDEFGHIJKLMNOPQR"))      # natural causes
    print(f"{len(d)} deaths; natural {nat.mean():.1%}; unknown age {d.age.isna().mean():.2%}; bad date {d.date.isna().sum()}")
    d = d[nat & d.date.notna()]
    r = pd.DataFrame({g: d[d.age.between(a, b)].groupby("date").size() for g, (a, b) in GROUPS.items()})
    r["covid"] = d[d.CAUSABAS.str[:3] == "B34"].groupby("date").size()
    r = r.reindex(pd.date_range("2016-01-01", "2025-12-31")).fillna(0).astype(int)
    r.to_csv(out); return r


def exposure_points(src="data/cache/hourly.json", key=None):
    """Daily maximum heat index at each reference point, one column per point."""
    j = json.load(open(p(src))); j = j[key] if key else j; o = {}
    for n, d in j.items():
        d = pd.DataFrame({k: d[k] for k in ("time", "temperature_2m", "relative_humidity_2m")}).dropna()
        d["hi"] = f2c(heat_index_f(d.temperature_2m, d.relative_humidity_2m)); g = d.groupby(pd.to_datetime(d.time).dt.normalize()).hi
        o[n] = g.max()[g.size() == 24]
    return pd.DataFrame(o).dropna()


def exposure(src="data/cache/hourly.json", key=None):
    j = json.load(open(p(src))); j = j[key] if key else j
    fr = []
    for n, d in j.items():
        d = pd.DataFrame({k: d[k] for k in ("time", "temperature_2m", "relative_humidity_2m")}).dropna()
        d["hi"] = f2c(heat_index_f(d.temperature_2m, d.relative_humidity_2m)); d["day"] = pd.to_datetime(d.time).dt.normalize()
        g = d.groupby("day"); x = g.agg(himax=("hi", "max"), himean=("hi", "mean"), tmean=("temperature_2m", "mean"), n=("hi", "size"))
        fr.append(x[x.n == 24].drop(columns="n"))
    return pd.concat(fr).groupby(level=0).mean()


class Model:
    """Natural spline in exposure (knots P50, P90) x lag spline over 0..L."""
    def __init__(s, y, x, L=7, dfyr=7, drop=COVID, knots=(50, 90), extra=None):
        s.L = L; s.k = np.percentile(x, knots); s.b = (x.min(), x.max())
        s.lagb = np.eye(L+1) if L < 3 else np.asarray(dmatrix("cr(l, df=3) - 1", {"l": np.arange(L+1)}))
        X = np.stack([s.eb(x.shift(l).fillna(x.mean()).values) for l in range(L+1)], 2)       # n, e, lag
        cb = np.einsum("nel,lk->nek", X, s.lagb).reshape(len(x), -1)
        t = np.arange(len(x)); ny = len(x)/365.25
        T = np.asarray(dmatrix(f"cr(t, df={round(dfyr*ny)}) - 1", {"t": t}))
        dow = pd.get_dummies(x.index.dayofweek, drop_first=True).values.astype(float)
        if extra is not None: dow = np.hstack([dow, extra])
        keep = np.ones(len(x), bool); keep[:L] = False
        for a, b in drop: keep &= ~((x.index >= a) & (x.index <= b))
        Z = np.hstack([cb, T, dow])[keep]; Z = Z[:, np.abs(Z).sum(0) > 1e-9]
        fit = sm.GLM(y.values[keep], Z, family=sm.families.Poisson()).fit(scale="X2")
        nc = cb.shape[1]; s.beta, s.V = fit.params[:nc], fit.cov_params()[:nc, :nc]; s.disp = fit.scale; s.x, s.y, s.keep = x, y, keep
        s.sim = np.random.default_rng(SEED).multivariate_normal(s.beta, s.V, NSIM)
        s.mmt = None
    def eb(s, v):
        v = np.clip(v, *s.b); K = [s.b[0], *s.k, s.b[1]]
        d = lambda j: (np.clip(v-K[j], 0, None)**3 - np.clip(v-K[-1], 0, None)**3)/(K[-1]-K[j])
        return np.column_stack([v-K[0]] + [(d(j)-d(len(K)-2))/1000 for j in range(len(K)-2)])
    def cum(s, v, ref):
        D = s.eb(np.atleast_1d(v)) - s.eb(np.array([ref])); return np.einsum("ne,k->nek", D, s.lagb.sum(0)).reshape(len(D), -1)
    def rr(s, v, ref):
        A = s.cum(v, ref); q = np.percentile(np.exp(A @ s.sim.T), [2.5, 97.5], axis=1)
        return np.exp(A @ s.beta), q[0], q[1]
    def attributable(s, ref, thr):
        """Backward attributable deaths on kept days from exposure above thr in the lag window."""
        X = np.stack([s.eb(s.x.shift(l).bfill().values) - s.eb(np.array([ref])) for l in range(s.L+1)], 2)
        on = np.stack([(s.x.shift(l).bfill().values > thr) for l in range(s.L+1)], 1)
        A = np.einsum("nel,nl,lk->nek", X, on, s.lagb).reshape(len(s.x), -1)[s.keep]; y = s.y.values[s.keep]
        f = lambda b: ((1-np.exp(-(A @ b.T))).T * y).sum(-1)
        return float(f(s.beta)), *map(float, np.percentile(f(s.sim), [2.5, 97.5]))


def main():
    D, E = deaths(), exposure().loc["2016":"2025"]
    import downscale as ds
    full = ds.city(ds.local()); lin = ds.city(ds.local(bend=False)); x = full.loc[E.index].rename("himax"); D = D.loc[E.index]; q = lambda k: float(np.percentile(x, k)); yrs = lambda m: m.keep.sum()/365.25
    D["all"] = D[list(GROUPS)].sum(axis=1)
    res = {"p95": q(95), "p99": q(99), "max": float(x.max()), "days": len(x), "deaths_used": {}, "groups": {}}
    grid = np.linspace(q(1), x.max(), 60); base = Model(D["all"], x)
    inner = np.linspace(q(5), q(90), 80); low = float(inner[np.argmin(base.rr(inner, q(50))[0])]); ref = REF
    res["reference"] = ref; res["lowest_mortality_at"] = low; print("dispersion", round(base.disp, 2), "min-mortality HI max", round(low, 1), "p95", round(q(95), 1), "p99", round(q(99), 1), "max", round(x.max(), 1))
    for g in ["all", *GROUPS]:
        m = base if g == "all" else Model(D[g], x); r = m.rr(grid, ref)
        o = {"grid": grid.round(2).tolist(), "rr": r[0].round(4).tolist(), "lo": r[1].round(4).tolist(), "hi": r[2].round(4).tolist()}
        for nme, v in (("p95", q(95)), ("p99", q(99)), ("hi40", 40.), ("hi44", 44.)): o["rr_"+nme] = [round(float(z[0]), 3) for z in m.rr(v, ref)]
        a = m.attributable(ref, q(95)); n = yrs(m); o["extreme_heat_deaths_per_year"] = [round(z/n) for z in a]
        a = m.attributable(ref, ref); o["all_heat_deaths_per_year"] = [round(z/n) for z in a]
        o["deaths_per_year"] = round(m.y.values[m.keep].sum()/n); res["groups"][g] = o
        print(g, {k: v for k, v in o.items() if k not in ("grid", "rr", "lo", "hi")})
    # sensitivity: RR at P99 vs the same reference (or the metric's own percentile)
    pr = float((x < ref).mean()*100); S = {}
    for lab, kw, ex, y in [("main", {}, x, D["all"]), ("lag 0-3", {"L": 3}, x, D["all"]), ("lag 0-14", {"L": 14}, x, D["all"]), ("time df 5/yr", {"dfyr": 5}, x, D["all"]),
                           ("time df 10/yr", {"dfyr": 10}, x, D["all"]), ("knots P75,P95", {"knots": (75, 95)}, x, D["all"]),
                           ("all years, COVID deaths removed", {"drop": []}, x, D["all"]-D.covid), ("ERA5-Land, not downscaled", {}, E.himax, D["all"]), ("straight-line downscaling bridge", {}, lin.loc[E.index], D["all"]), ("mean temperature", {}, E.tmean, D["all"]), ("mean heat index", {}, E.himean, D["all"]),
                           ("without 2023, the hottest year", {"drop": COVID + [("2023-01-01", "2023-12-31")]}, x, D["all"])]:
        m = Model(y, ex, **kw); S[lab] = [round(float(z[0]), 3) for z in m.rr(np.percentile(ex, 99), np.percentile(ex, pr))]
    # placebo: next week's heat should not predict today's deaths
    m = Model(D["all"], x.shift(-21).ffill()); S["placebo (heat 3 weeks later)"] = [round(float(z[0]), 3) for z in m.rr(q(99), ref)]
    res["sensitivity"] = S
    for k, v in S.items(): print(f"  {k:34s} {v}")
    json.dump(res, open(p("data/mortality.json"), "w"), indent=1)


if __name__ == "__main__": main()
