"""Live forecasts: download the latest runs and turn them into calibrated odds."""
import datetime as dt
import functools
import json
import os

import numpy as np

from . import api, wpc
from .config import DATA, DERIVED_MODELS, KUCHERA_MODELS, LEVELS, RIDGE_KM, RIDGE_RISE, SHORT_MODELS, SNOW_MODELS, TOTAL_MODELS, WPC_WEIGHT
from .features import arr, raw_totals, regime, summarize, windows
from .model import load, predict

URL = "https://api.open-meteo.com/v1/forecast"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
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


def elevations(lat, lon):
    """Ground height in meters at points around a town. Saved, because each point costs a call and land stays put."""
    f = DATA / "terrain.json"
    key = f"{lat[0]:.3f},{lon[0]:.3f},{RIDGE_KM},{len(lat)}"
    try:
        saved = json.loads(f.read_text())
    except (OSError, ValueError):
        saved = {}
    if key not in saved:
        saved[key] = api.get(ELEVATION_URL, dict(latitude=",".join(f"{v:.4f}" for v in lat),
                                                 longitude=",".join(f"{v:.4f}" for v in lon)), len(lat))[0]["elevation"]
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(saved))
        os.replace(tmp, f)  # never leave a half-written file for another lookup
    return np.array([np.nan if v is None else v for v in saved[key]], float)


def high_ground(lat, lon):
    """The highest of 49 evenly spread points near a town, or None where the land is not mountainous.

    Returns dict(lat, lon, feet, town_feet, miles, bearing).
    """
    i = np.arange(50)  # a sunflower spiral, starting at the town itself
    km, turn = RIDGE_KM * np.sqrt(i / 49), np.radians(i * 137.508)
    la = lat + km * np.cos(turn) / 111.2
    lo = lon + km * np.sin(turn) / (111.2 * np.cos(np.radians(lat)))
    elev = elevations(la, lo)
    if not np.isfinite(elev[0]):
        return None
    k = int(np.nanargmax(elev))
    if elev[k] - elev[0] < RIDGE_RISE:
        return None
    return dict(lat=float(la[k]), lon=float(lo[k]), feet=elev[k] * 3.28084, town_feet=elev[0] * 3.28084,
                miles=km[k] / 1.609, bearing=float(np.degrees(turn[k]) % 360))


@functools.lru_cache(maxsize=None)  # also keeps an outage from slowing down every step of a lookup
def official(lat, lon, ends):
    """{window end: (chance of each threshold, {percentile: inches})} from WPC, or {} when it has nothing.

    ends is a tuple of window ends.
    """
    try:
        return wpc.at(lat, lon, ends, now())
    except wpc.Down:
        return {}


def with_wpc(lat, lon, rows):
    """Mix WPC's chances into the models' on the days WPC covers."""
    center = official(lat, lon, tuple(end for end, _ in rows))
    return [(end, (1 - WPC_WEIGHT) * row + WPC_WEIGHT * center[end][0] if end in center else row)
            for end, row in rows]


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
    rows = [(w[1], row) for w, row in zip(wins, predict(load(), d))]
    return with_wpc(lat, lon, rows)


def totals(lat, lon, ends):
    """{window end: (Kuchera inches, 10:1 inches)}, each an array with one value per model covering that day."""
    hourly, _ = download(lat, lon, TOTAL_GROUPS)

    def series(model, var):
        return arr(hourly, f"{var}_{model}")

    out = {}
    for s, e in windows(hourly["time"]):
        end = dt.datetime.fromisoformat(e + "T12:00")
        if end in ends:
            kuchera, ten = (v[np.isfinite(v)] for v in raw_totals(series, s))
            if len(kuchera) and len(ten):
                out[end] = (kuchera, ten)
    return out
