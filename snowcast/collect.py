"""Build the training set: random places x random 14-day blocks from past winters.

Places and blocks are drawn without looking at what fell, so snow frequency stays honest.
"""
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import api, obs
from .config import ARCHIVE_START, DATA, DERIVED_MODELS, SHORT_MODELS, SNOW_MODELS, TRAIN_LEADS
from .features import arr, summarize, windows
from .geo import in_conus

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)
LOCS = 20
REPS = 2  # random place sets per two-week block; more improves training but uses more allowance


def blocks(today=None):
    today = today or dt.date.today()
    out = []
    for y in range(2024, today.year + 1):
        d = dt.date(y, 11, 16)
        while d <= dt.date(y + 1, 3, 22) and d + dt.timedelta(days=15) < today:
            out.append(d)
            d += dt.timedelta(days=14)
    return out


def places(seed, n=LOCS):
    rng = np.random.default_rng(seed)
    la, lo = rng.uniform(25, 49.4, 4000), rng.uniform(-124.7, -67, 4000)
    keep = in_conus(la, lo)
    la, lo = la[keep], lo[keep]
    p = np.where((la > 38) | ((lo < -103) & (la > 34)), 1.0, np.where(la > 34, 0.45, 0.08))
    k = rng.random(len(la)) < p
    return np.round(la[k][:n], 3), np.round(lo[k][:n], 3)


def path(job):
    return RAW / f"{job[0]:%Y%m%d}_{job[1]}.json"


def archived(models, start):
    return [m for m in models if ARCHIVE_START.get(m, "") <= str(start)]


def missing_models(job):
    """Models added to Snowcast after this batch was downloaded."""
    have = json.loads(path(job).read_text())[0]["hourly"]
    return [m for m in archived(ARCHIVE_START, job[0]) if not any(k.endswith(m) for k in have)]


def backfill(job):
    models = missing_models(job)
    f = path(job)
    merged = json.loads(f.read_text())
    res = api.get(URL, dict(latitude=",".join(str(m["lat"]) for m in merged),
                            longitude=",".join(str(m["lon"]) for m in merged),
                            start_date=str(job[0]), end_date=str(job[0] + dt.timedelta(days=13)),
                            # a second model makes the service label each series with its model name
                            models=",".join(models + ["gfs_hrrr"]), hourly="snowfall_previous_day1"),
                  api.estimate(len(merged), 14, len(models) + 1), wait=True)
    for m, r in zip(merged, res):
        m["hourly"].update({k: v for k, v in r["hourly"].items() if any(k.endswith(n) for n in models)})
    f.write_text(json.dumps(merged))


def fetch(job):
    start, rep = job
    f = path(job)
    if f.exists():
        return backfill(job)
    la, lo = places(int(f"{start:%Y%m%d}") * 100 + rep)
    base = dict(latitude=",".join(map(str, la)), longitude=",".join(map(str, lo)),
                start_date=str(start), end_date=str(start + dt.timedelta(days=13)))
    groups = [(SNOW_MODELS, ["snowfall"], TRAIN_LEADS),
              (DERIVED_MODELS, ["precipitation", "temperature_2m", "wind_direction_10m"], TRAIN_LEADS),
              (archived(SHORT_MODELS, start), ["snowfall"], [1])]
    merged = [dict(lat=float(a), lon=float(b), hourly={}) for a, b in zip(la, lo)]
    for models, vs, leads in groups:
        names = [f"{v}_previous_day{n}" for v in vs for n in leads]
        res = api.get(URL, base | dict(models=",".join(models), hourly=",".join(names)),
                      api.estimate(len(la), 14, len(names) * len(models)), wait=True)
        for m, r in zip(merged, res):
            m["elev"] = r["elevation"]
            m["hourly"].update(r["hourly"])
    f.write_text(json.dumps(merged))


def jobs(reps):
    return [(b, r) for r in range(reps) for b in blocks()]


def download(reps=REPS):
    todo = [j for j in jobs(reps) if not path(j).exists() or missing_models(j)]
    print(f"{len(todo)} batches to fetch", flush=True)
    with ThreadPoolExecutor(2) as p:
        for i, _ in enumerate(p.map(fetch, todo), 1):
            print(f"forecasts {i}/{len(todo)}  calls today {api.used(86400):.0f}", flush=True)


def download_obs():
    days = sorted({b + dt.timedelta(days=i) for b in blocks() for i in range(1, 14)})
    with ThreadPoolExecutor(4) as p:
        ok = sum(g is not None for g in p.map(obs.day, days))
    print(f"observed snowfall: {ok}/{len(days)} days", flush=True)


def table():
    """Flatten everything downloaded into arrays, one row per place, day and lead."""
    rows = []
    for f in sorted(RAW.glob("*.json")):
        locs = json.loads(f.read_text())
        la, lo = np.array([m["lat"] for m in locs]), np.array([m["lon"] for m in locs])
        wins = windows(locs[0]["hourly"]["time"])
        truth = {e: obs.at(dt.date.fromisoformat(e), la, lo) for _, e in wins}
        for i, m in enumerate(locs):
            cache = {}
            for lead in TRAIN_LEADS:
                def series(model, var):
                    k = f"{var}_previous_day{lead}_{model}"
                    if k not in cache:
                        cache[k] = arr(m["hourly"], k)
                    return cache[k]
                for s, e in wins:
                    y = truth[e][i]
                    if not np.isfinite(y):
                        continue
                    x, t, q, w = summarize(series, s)
                    if np.isfinite(t) and np.isfinite(x).sum() >= 4:
                        rows.append([int(e.replace("-", "")), la[i], lo[i], m["elev"], lead, t, q, w, y, *x])
    a = np.array(rows, float)
    np.save(DATA / "table.npy", a)
    return a
