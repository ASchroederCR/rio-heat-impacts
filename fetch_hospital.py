"""Public (SUS) hospital admissions of Rio residents, SIH/DATASUS -> data/cache/sih/*.parquet.
Downloads each monthly state file, keeps Rio residents and the needed fields, then drops the raw file."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from dbc import read_dbc
from process_data import p

COLS = ["MUNIC_RES", "DT_INTER", "IDADE", "COD_IDADE", "CEP", "DIAG_PRINC", "CAR_INT", "IDENT", "MORTE", "ESPEC", "N_AIH"]
URL = "ftp://ftp.datasus.gov.br/dissemin/publicos/SIHSUS/200801_/Dados/"
OUT = p("data/cache/sih"); os.makedirs(OUT, exist_ok=True); os.makedirs(p("raw/sih"), exist_ok=True)


def one(ym):
    out = os.path.join(OUT, f"{ym}.parquet")
    if os.path.exists(out): return None
    raw = p("raw/sih", f"RDRJ{ym}.dbc")
    r = subprocess.run(["curl", "-s", "--retry", "3", "-m", "150", "-o", raw, URL + f"RDRJ{ym}.dbc"])
    if r.returncode: return f"{ym}: download failed ({r.returncode})"
    try: d = read_dbc(raw, COLS)
    except Exception as e: return f"{ym}: {e}"
    d[d.MUNIC_RES == "330455"].drop(columns="MUNIC_RES").to_parquet(out); os.remove(raw)


if __name__ == "__main__":
    months = [f"{y%100:02d}{m:02d}" for y in range(2016, 2027) for m in range(1, 13) if (y, m) <= (2026, 10)]
    with ThreadPoolExecutor(4) as ex: bad = [x for x in ex.map(one, months) if x]
    print("files", len(os.listdir(OUT)), "of", len(months), "problems", bad)
