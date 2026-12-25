"""Live forecasts: download the latest runs and turn them into calibrated odds."""
import datetime as dt

import numpy as np

from . import api
from .config import DERIVED_MODELS, KUCHERA_MODELS, LEVELS, SHORT_MODELS, SNOW_MODELS, TOTAL_MODELS
from .features import arr, raw_totals, regime, summarize, windows
from .model import load, predict

URL = "https://api.open-meteo.com/v1/forecast"
DAYS = 5
GROUPS = [(SNOW_MODELS, ["snowfall"]),
          (DERIVED_MODELS + SHORT_MODELS,
           ["precipitation", "temperature_2m", "wind_direction_10m", "snowfall"])]
# Only downloaded when snow is likely enough to estimate a total.
TOTAL_GROUPS = [(TOTAL_MODELS, ["snowfall_water_equivalent"]),
                (KUCHERA_MODELS, ["temperature_2m", "surface_pressure"] + [f"temperature_{p}hPa" for p in LEVELS])]


def now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def live_windows(times):
    """The next five 12Z-12Z windows with at least half a day left, with lead in days."""
    out, t0 = [], now()
    for s, e in windows(times):
        end = dt.datetime.fromisoformat(e + "T12:00")
        if end > t0 + dt.timedelta(hours=12):
            out.append((s, end, max(0.5, (end - dt.timedelta(hours=12) - t0).total_seconds() / 86400)))
    return out[:DAYS]


def download(lat, lon, groups=GROUPS):
    costs = [api.estimate(1, 8, len(m) * len(v)) for m, v in groups]
    api.require(sum(costs))
    hourly, elev = {}, np.nan
    for (models, names), cost in zip(groups, costs):
        r = api.get(URL, dict(latitude=f"{lat:.3f}", longitude=f"{lon:.3f}", hourly=",".join(names),
                              models=",".join(models), past_days=1, forecast_days=7), cost)[0]
        elev = r["elevation"]
        hourly.update(r["hourly"])
    return hourly, elev


def odds(lat, lon):
    """[(window end in UTC, chance of reaching each threshold)] for one place."""
    hourly, elev = download(lat, lon)

    def series(model, var):
        return arr(hourly, f"{var}_{model}")

    wins = live_windows(hourly["time"])
    parts = [summarize(series, s) for s, _, _ in wins]
    n = len(wins)
    d = dict(lat=np.full(n, lat), lon=np.full(n, lon), elev=np.full(n, float(elev)),
             lead=np.array([w[2] for w in wins]), x=np.maximum([p[0] for p in parts], 0),
             temp=np.array([p[1] for p in parts]), qpf=np.array([p[2] for p in parts]),
             wind=np.array([p[3] for p in parts]))
    d["reg"] = regime(d["lat"], d["lon"], d["elev"], d["temp"], d["qpf"], d["wind"])
    return [(w[1], row) for w, row in zip(wins, predict(load(), d))]


def totals(lat, lon, ends):
    """{window end: (Kuchera inches, models, 10:1 inches, models)}, plain averages of the models covering each day."""
    hourly, _ = download(lat, lon, TOTAL_GROUPS)

    def series(model, var):
        return arr(hourly, f"{var}_{model}")

    out = {}
    for s, e in windows(hourly["time"]):
        end = dt.datetime.fromisoformat(e + "T12:00")
        if end in ends:
            kuchera, ten = (v[np.isfinite(v)] for v in raw_totals(series, s))
            if len(kuchera) and len(ten):
                out[end] = (kuchera.mean(), len(kuchera), ten.mean(), len(ten))
    return out
