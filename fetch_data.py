"""Refresh the inputs for the Rio heat exposure / vulnerability analysis.

  python fetch_data.py          incremental heat pull + any missing static inputs
  python fetch_data.py --full   re-download the whole heat series

Credentials: HEAT_API_USERNAME / HEAT_API_KEY, else first row of ../Heat_API/cr_keys.csv.
Census and boundary files are fetched once into raw/ (see README.md for sources).
"""
import csv, json, os, sys, time
from datetime import date, timedelta
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "data", "cache")
# address is not public: set HEAT_API_URL, or keep it in the local (git-ignored) credentials file
API = os.environ.get("HEAT_API_URL") or json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "us-heat-metrics", "credentials.json")))["api_url"]
PROJECT = "rio-de-janeiro-bairros-2026"
REFRESH_DAYS = 12   # recent days are first served from a forecast source, then replaced by ERA5

# Reference points for the hourly city series (approximate bairro centres)
POINTS = {"Centro": (-22.906, -43.180), "Bangu": (-22.875, -43.465),
          "Barra da Tijuca": (-23.000, -43.365), "Santa Cruz": (-22.920, -43.685)}


def creds():
    if os.environ.get("HEAT_API_KEY"):
        return os.environ["HEAT_API_USERNAME"], os.environ["HEAT_API_KEY"]
    with open(os.path.join(BASE, "..", "Heat_API", "cr_keys.csv"), encoding="utf-8-sig") as f:
        r = next(csv.DictReader(f))
    return r["username"].strip(), r["key"].strip()


def call(action, payload):
    user, key = creds()
    for i in range(6):
        r = requests.post(API, json={"username": user, "key": key, "action": action, "payload": payload}, timeout=120)
        if r.status_code != 503:
            r.raise_for_status()     # never retry auth errors: 5 failures lock the account
            return r.json()
        time.sleep(5 * 2 ** i)
    raise RuntimeError("API still warming up")


def save(name, obj):
    with open(os.path.join(CACHE, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def fetch_heat(full):
    path, old, start = os.path.join(CACHE, "heat.json"), [], None
    if os.path.exists(path) and not full:
        old = json.load(open(path, encoding="utf-8"))
        start = str(date.fromisoformat(max(r["date"] for r in old)) - timedelta(days=REFRESH_DAYS))
    new = []
    while True:
        p = {"project_id": PROJECT, "limit": 500, "offset": len(new)}
        if start:
            p["date_from"] = start
        d = call("evaluate-heat-risk", p)
        new += d["metrics"]
        if not d["metrics"] or len(new) >= d["total_rows"]:
            break
    seen = {(r["name"], r["date"]) for r in new}
    rows = [r for r in old if (r["name"], r["date"]) not in seen] + new
    save("heat.json", rows)
    print(f"heat: {len(new)} fetched, {len(rows)} total, to {max(r['date'] for r in rows)}")


def fetch_hourly():
    """Hourly ERA5-Land 2016-> for a few points: like-for-like daily-max climatology and hours/day."""
    end = str(date.today() - timedelta(days=6))
    out = {}
    for name, (lat, lon) in POINTS.items():
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
            "latitude": lat, "longitude": lon, "start_date": "2016-01-01", "end_date": end,
            "hourly": "temperature_2m,relative_humidity_2m", "models": "era5_land",
            "timezone": "America/Sao_Paulo"})
        r.raise_for_status()
        h = r.json()["hourly"]
        # last few days: forecast-model hours, provisional until ERA5-Land arrives
        f = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
            "latitude": lat, "longitude": lon, "past_days": 9, "forecast_days": 1,
            "hourly": "temperature_2m,relative_humidity_2m", "timezone": "America/Sao_Paulo"})
        f.raise_for_status()
        f = f.json()["hourly"]
        done = {t for t, v in zip(h["time"], h["temperature_2m"]) if v is not None}
        keep = [i for i, t in enumerate(h["time"]) if t in done]
        extra = [i for i, t in enumerate(f["time"]) if t not in done and t > max(done)]
        out[name] = {k: [h[k][i] for i in keep] + [f[k][i] for i in extra] for k in h}
        out[name]["provisional_from"] = f["time"][extra[0]] if extra else None
    save("hourly.json", out)
    print("hourly: to", end)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    fetch_heat("--full" in sys.argv)
    save("vuln.json", call("get-vulnerability-data", {"project_id": PROJECT}))
    fetch_hourly()
