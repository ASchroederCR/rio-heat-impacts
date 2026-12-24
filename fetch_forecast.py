"""Six-day heat forecast -> data/cache/forecast.json.
Uses the HeatReady forecast layer when the Rio project has one; otherwise asks Open-Meteo directly
(the source the API names for that layer). Hourly points are always fetched for the city chart."""
import json, os, requests
import fetch_data as f

d = f.call("evaluate-heat-risk", {"project_id": f.PROJECT, "include_forecast": True, "limit": 500,
                                  "date_from": str(f.date.today())})
api, total = [r for r in d["metrics"] if r["data_source"] == "forecast"], d["total_rows"]
n = len(d["metrics"])
while n < total and d["metrics"]:
    d = f.call("evaluate-heat-risk", {"project_id": f.PROJECT, "include_forecast": True, "limit": 500, "offset": n,
                                      "date_from": str(f.date.today())})
    n += len(d["metrics"]); api += [r for r in d["metrics"] if r["data_source"] == "forecast"]
pts = {}
for name, (lat, lon) in f.POINTS.items():
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
        "latitude": lat, "longitude": lon, "past_days": 9, "forecast_days": 7,
        "hourly": "temperature_2m,relative_humidity_2m", "timezone": "America/Sao_Paulo"})
    r.raise_for_status(); pts[name] = r.json()["hourly"]
json.dump({"issued": str(f.date.today()), "api_rows": api, "points": pts}, open(os.path.join(f.CACHE, "forecast.json"), "w"))
print("API forecast rows:", len(api), "| Open-Meteo hours per point:", len(pts["Centro"]["time"]))
