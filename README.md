# Rio heat exposure and vulnerability

167 bairros, HeatReady project `rio-de-janeiro-bairros-2026`. Live page: https://aschroedercr.github.io/rio-heat-impacts/

`fetch_data.py` needs HeatReady API access.

    python fetch_data.py      # heat (incremental), vulnerability, hourly baseline -> data/cache/
    .venv/Scripts/python process_data.py  # -> data/bairros.csv, daily.csv, summary.json, rio.js; run again after mortality.py
    .venv/Scripts/python downscale.py     # optional: checks the downscaling bridge
    python fetch_forecast.py  # optional: saves HeatReady's own Rio forecast rows once they exist (not used by the chart)
    .venv/Scripts/python downscale.py --bridge  # -> data/forecast_bridge.json, used by the daily refresh
    .venv/Scripts/python refresh_forecast.py    # -> plots/5_forecast.png (both themes), data/forecast.csv
    .venv/Scripts/python mortality.py    # -> data/mortality.json (deaths cached in deaths_daily.csv)
    .venv/Scripts/python make_plots.py   # -> plots/*.png
    .venv/Scripts/python fetch_hospital.py       # SIH admissions, 130 monthly files, about 5 min the first time
    .venv/Scripts/python hospital_data.py        # clean admissions, postcode -> bairro
    .venv/Scripts/python hospital.py             # -> data/hospital.json, hospital_regions.csv, hospital_bairros.csv
    .venv/Scripts/python make_hospital_plots.py  # -> plots/7 to 11

Run both plot scripts a second time with `FIG_THEME=dark` set to refresh `plots/dark/`, which the page shows in dark mode.

The mortality, hospital and plot scripts need `requirements.txt` (matplotlib, statsmodels, numba), installed in `.venv/`.

## Method
- **Exposure (space):** HeatReady downscaled daily maximum heat index (`downscaled.metrics.day_hi_max`), mean of Sep 1-Dec 8, 2026, 165 bairros. Santa Cruz and Jacarepagua have none and are not ranked.
- **Limits of the downscaling:** HeatReady marks every Rio value `spatial_ranking: unproven`, 73% `out_of_distribution`, and gives a median 95% margin of +-3.8 C, against 1 C of spread (SD) between bairros. If those errors were independent, only about 5 of the hottest 20 would stay in the list. Only 5 of the 20 are also in the surface-temperature top 20.
- **History (`downscale.py`):** no downscaled values exist before Sep 2026, so 2016-2025 is estimated per bairro from ERA5-Land at four points, fitted on the 99 published days with a bend at 32 C. Gaps between the points are capped at the range seen in those days. Held-out error 0.64 C; -0.19 C on the 15 hottest days. It assumes the spring pattern holds all year.
- **Two profiles:** heat x low income/favela share, and heat x share aged 60+. Age and low income correlate at about -0.75 across bairros, so a single composite cancels them out. A single composite was tried first and its ranking was unstable.
- **Uncertainty:** 4,000 runs vary the weights, rank vs min-max scaling, geometric vs arithmetic mean, and 0-50% satellite surface temperature. "Reliable" means top 20 in at least 80% of runs.
- **Hazard (time):** city-average downscaled daily maximum heat index against the same +-15 days in 2016-2025. The hours-above-36 C count still uses ERA5-Land at four points, because downscaled hours are not published. Days after the last ERA5-Land day use forecast-model hours and are provisional.
- **`level` in daily.csv:** the city's NC hour criteria applied in hindsight to the hottest of four modelled points. Not the official level, and it over-triggers: it gives 5 on Dec 15 and 19, when press reports say the first Calor 5 was Dec 23.

## Heat and deaths (`mortality.py`)
- Daily natural-cause deaths of Rio residents, SIM/DATASUS 2016-2025, by age. Quasi-Poisson distributed-lag model, lag 0-7 days, 7 df/year for season and trend, day of week. Mar 2020-Mar 2022 left out.
- Exposure: city-average downscaled daily maximum heat index. "Extreme" is above the all-year 95th percentile (39.9 C); the season chart instead uses a percentile for the time of year.
- Sensitivity checks are in `data/mortality.json`. The placebo (heat three weeks later) gives RR 0.971 (0.939-1.005), slightly below 1, so expect a few percent of residual seasonal error.
- Citywide only: the public files have no bairro of residence.

## Heat and hospital admissions (`hospital.py`)
- Urgent public-system (SUS) admissions of Rio residents for natural causes, SIH/DATASUS, by admission date, 2016-2025. Private care is missing. 2026 is downloaded but left out because recent months are incomplete.
- Continuation records and duplicates removed. Mental health, pregnancy, injury and contact codes left out. Same model as deaths, plus holiday and 1st-of-month terms (5.9% of admissions are dated the 1st).
- RR at 40 C against 29 C: all ages 1.02 (0.99-1.05); aged 80+ 1.12 (1.05-1.20). Dehydration and gut infection 1.41 (1.11-1.82), about 421 admissions a year. Sensitivity runs are in `data/hospital.json`. Run `mortality.py` first: `REF` there sets the 29 C comparison day for all deaths and admissions results. The lowest mortality is at about 31 C.
- Bairro comes from the home postcode, placed with the 2022 census address register (CNEFE). 81% of admissions are placed; 67 postcodes with implausibly many admissions per address (for example 23555-012 in Santa Cruz) are not placed, so rates are too low in some bairros, Santa Cruz especially.
- No detectable difference in the heat effect between planning regions, or between hotter and cooler or poorer and richer bairros. Each region uses its own downscaled series, but day-to-day changes are almost the same everywhere (r about 0.99), so this has little power to separate local heat from citywide heat.

## Daily forecast
The GitHub Action `.github/workflows/forecast.yml` runs `refresh_forecast.py` at 09:17 UTC (06:17 in Rio) and republishes the chart. It uses public Open-Meteo data only. If data is missing or implausible it fails and the previous chart stays. Only the forecast chart refreshes; everything else on the page is fixed at its last manual update.

## Sources (raw/, not in git)
- Bairro boundaries: Prefeitura/IPP `Limites_administrativos/MapServer/4` on pgeo3.rio.rj.gov.br -> `raw/bairros.geojson`
- IBGE Censo 2022: `RJ_setores_CD2022.gpkg` (filtered to CD_MUN 3304557 -> `raw/setores/rio.gpkg`), sector demography and income CSVs (filtered -> `demo_rio.csv`, `renda_rio.csv`)
- Deaths: ftp.datasus.gov.br `SIM/CID10/DORES/DORJ2016-2025.dbc` -> `raw/sim/`, read by `dbc.py`
- Admissions: ftp.datasus.gov.br `SIHSUS/200801_/Dados/RDRJyymm.dbc` -> `data/cache/sih/`
- Addresses: IBGE CNEFE 2022, `3304557_RIO_DE_JANEIRO.zip` -> `raw/cnefe/rio.zip`
- Level criteria: Protocolo de Enfrentamento ao Calor Extremo, 2024, Art. 5 -> `raw/protocolo/protocolo.pdf`
