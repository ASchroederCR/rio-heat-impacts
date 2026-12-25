"""Downscaled daily maximum heat index (C) by bairro.

HeatReady publishes downscaled values for Rio only from Sep 1, 2026. For other days each bairro's
value is estimated from ERA5-Land at the four reference points, using a linear fit on the days
that do have downscaled values, bending at 32 C because the downscaling adds less on hot days.
That keeps the model's bairro pattern but cannot add new detail. Santa Cruz and Jacarepagua have
no downscaled values and are left out.
"""
import json
import numpy as np, pandas as pd
from process_data import p, f2c
from mortality import exposure_points


def published():
    r = json.load(open(p("data/cache/heat.json"), encoding="utf-8"))
    k = [(q["date"], q["name"], q["downscaled"]) for q in r if (q.get("downscaled") or {}).get("applied")]
    f = lambda g: pd.DataFrame([(pd.Timestamp(a), b, g(d)) for a, b, d in k], columns=["date", "name", "v"]).pivot(index="date", columns="name", values="v")
    return {"himax": f(lambda d: f2c(d["metrics"]["day_hi_max"])), "tmax": f(lambda d: d["metrics"]["day_t2m_max"]),
            "tmin": f(lambda d: d["metrics"]["day_t2m_min"]), "ci": f(lambda d: d["tmax"]["ci95_c"])}


def design(P, lim, bend=True):
    """lim: range of each point's gap from the mean seen in the fit; gaps beyond it are capped, not extrapolated."""
    m = P.mean(axis=1); X = [np.ones(len(P)), m] + ([(m-32).clip(lower=0)] if bend else []) + [(P[c]-m).clip(*lim[c]) for c in P.columns[:3]]
    return np.column_stack([np.asarray(x) for x in X])


def limits(P):
    m = P.mean(axis=1); return {c: (float((P[c]-m).min()), float((P[c]-m).max())) for c in P.columns[:3]}


def fit(Y, P, bend=True):
    lim = limits(P.loc[Y.index]); return np.linalg.lstsq(design(P.loc[Y.index], lim, bend), Y.values, rcond=None)[0], lim
def predict(B, P, cols, bend=True): return pd.DataFrame(design(P, B[1], bend) @ B[0], index=P.index, columns=cols)


def local(P=None, bend=True, use_published=True):
    """Day x bairro. Published values where they exist, estimated elsewhere. P: other point data, e.g. a forecast."""
    Y, base = published()["himax"], exposure_points()
    est = predict(fit(Y, base, bend), base if P is None else P, Y.columns, bend)
    if use_published: est.update(Y)
    return est


def city(L, pop=None):
    """Population-weighted mean over the bairros in L."""
    if pop is None: pop = pd.read_csv(p("data/bairros.csv"), encoding="utf-8-sig").set_index("bairro").population
    w = pop.reindex(L.columns); return (L*w).sum(axis=1)/w.sum()


def bridge():
    """Everything refresh_forecast.py needs: city-level fit, day-of-year climate and published values."""
    from fetch_data import POINTS
    Y, P = published()["himax"], exposure_points(); pop = pd.read_csv(p("data/bairros.csv"), encoding="utf-8-sig").set_index("bairro").population.reindex(Y.columns)
    c = city(local(use_published=False)).loc["2016":"2025"]; doy = c.index.dayofyear.values; cl = []
    B = fit(Y, P)
    for k in range(1, 367):
        g = abs(doy-k); z = c.values[np.minimum(g, 365-g) <= 15]; cl.append([k, round(float(np.median(z)), 2), round(float(np.quantile(z, .95)), 2)])
    json.dump({"points": POINTS, "points_order": list(P.columns), "coef": (B[0] @ (pop/pop.sum()).values).tolist(), "limits": B[1], "climate": cl,
               "published": {str(k.date()): round(float(v), 2) for k, v in city(Y).items()}}, open(p("data/forecast_bridge.json"), "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    import sys
    if "--bridge" in sys.argv: bridge(); sys.exit()
    D = published(); Y, P = D["himax"], exposure_points(); hot = Y.mean(axis=1).nlargest(15).index
    cv = pd.concat([predict(fit(Y.drop(b), P), P.loc[b], Y.columns)-Y.loc[b] for b in np.array_split(Y.index, 9)])
    r = {"days": len(Y), "bairros": Y.shape[1], "cv_rmse_c": round(float(np.sqrt((cv.values**2).mean())), 2), "cv_bias_hottest15_c": round(float(cv.loc[hot].values.mean()), 2),
         "spatial_sd_c": round(float(Y.mean().std()), 2), "published_ci95_c": round(float(np.nanmedian(D["ci"].values)), 1)}
    json.dump(r, open(p("data/downscale_check.json"), "w"), indent=1); print(r)
