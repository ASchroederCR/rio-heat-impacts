"""Build analysis tables from the cached admissions: data/cache/adm.parquet and data/cache/cep_bairro.parquet."""
import glob, zipfile
import geopandas as gpd, numpy as np, pandas as pd
from process_data import p


def cep_map():
    """Postcode -> bairro where most of its 2022 census addresses are."""
    z = zipfile.ZipFile(p("raw/cnefe/rio.zip"))
    d = pd.read_csv(z.open(z.namelist()[0]), sep=";", encoding="latin1", dtype={"CEP": str}, usecols=["CEP", "LATITUDE", "LONGITUDE"]).dropna()
    b = gpd.read_file(p("raw/bairros.geojson"))[["nome", "geometry"]].to_crs(4326)
    u = d.groupby(["CEP", "LATITUDE", "LONGITUDE"]).size().rename("n").reset_index()
    j = gpd.sjoin(gpd.GeoDataFrame(u, geometry=gpd.points_from_xy(u.LONGITUDE, u.LATITUDE), crs=4326), b, predicate="within")
    g = j.groupby(["CEP", "nome"]).n.sum().reset_index().sort_values("n")
    t = g.groupby("CEP").n.sum(); m = g.drop_duplicates("CEP", keep="last").set_index("CEP")
    m["share"] = m.n / t; m["addresses"] = t
    m[["nome", "share", "addresses"]].to_parquet(p("data/cache/cep_bairro.parquet")); return m


def admissions():
    d = pd.concat([pd.read_parquet(f).assign(cmpt=f[-12:-8]) for f in sorted(glob.glob(p("data/cache/sih/*.parquet")))], ignore_index=True)
    n0 = len(d); d = d[d.IDENT == "1"].drop_duplicates(["N_AIH", "DT_INTER"])
    d["date"] = pd.to_datetime(d.DT_INTER, format="%Y%m%d", errors="coerce")
    a = pd.to_numeric(d.IDADE, errors="coerce"); d["age"] = np.where(d.COD_IDADE == "4", a, np.where(d.COD_IDADE == "5", 100 + a, np.where(d.COD_IDADE.isin(["2", "3"]), 0, np.nan)))
    d["urgent"] = d.CAR_INT != "01"; d["icd"] = d.DIAG_PRINC.str[:3]; d["died"] = d.MORTE == "1"
    print("rows", n0, "after dropping continuations/duplicates", len(d))
    d = d.drop(columns=["N_AIH", "IDENT", "DT_INTER", "IDADE", "COD_IDADE", "MORTE", "CAR_INT", "DIAG_PRINC"])
    d.to_parquet(p("data/cache/adm.parquet")); return d


if __name__ == "__main__":
    m, d = cep_map(), admissions()
    d = d[d.date.between("2016-01-01", "2026-10-31")]
    y = d.date.dt.year; print(pd.DataFrame({"all": d.groupby(y).size(), "urgent": d[d.urgent].groupby(y).size(), "urgent A-N,R": d[d.urgent & d.icd.str[0].isin(list("ABCDEFGHIJKLMNR"))].groupby(y).size(), "psych F": d[d.icd.str[0] == "F"].groupby(y).size()}).to_string())
    u = d[d.urgent & d.icd.str[0].isin(list("ABCDEFGHIJKLMNR"))]; q = u.groupby([u.date.dt.year, u.date.dt.month]).size().unstack(); print(q.to_string())
    lag = (pd.to_datetime("20" + u.cmpt, format="%Y%m") - u.date).dt.days; print("days admission->file month pctl 50/90/95/99", np.percentile(lag, [50, 90, 95, 99]))
    j = u.join(m, on="CEP"); print("CEPs mapped", len(m), "median share in main bairro", m.share.median(), "share>=.8:", (m.share >= .8).mean().round(3)); print("admissions with mapped CEP", j.nome.notna().mean().round(3), "and share>=.8", (j.share >= .8).mean().round(3))
    un = j[j.nome.isna()].CEP.value_counts(); print("unmapped top", un.head(8).to_dict())
    c = j.groupby("CEP").agg(n=("icd", "size"), nome=("nome", "first"), addr=("addresses", "first")).assign(r=lambda x: x.n / x.addr).sort_values("n", ascending=False); print(c.head(25).round(1).to_string())
    print("weekday", u.groupby(u.date.dt.dayofweek).size().tolist(), "1st of month share", (u.date.dt.day == 1).mean().round(4))
    print("codes", {k: int((d.icd == k).sum()) for k in ["E86", "T67", "N17", "N39", "N20", "A09", "J18", "I50", "I64", "E11", "E14"]})
