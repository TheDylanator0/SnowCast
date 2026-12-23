"""Geography: country mask, lake fetch and coast distance."""
import json
from functools import lru_cache

import numpy as np

from .config import PKG

# Rough Atlantic shoreline, South Carolina to Maine.
ATLANTIC = np.array([(33.0, -79.3), (34.2, -77.8), (35.3, -75.6), (36.9, -76.0), (38.3, -75.1),
                     (39.4, -74.4), (40.5, -74.0), (41.0, -72.0), (41.3, -71.2), (41.7, -70.0),
                     (42.6, -70.6), (43.6, -70.2), (44.4, -68.2), (44.9, -67.0)])


@lru_cache
def _rings(name):
    out = []
    for f in json.loads((PKG / "geo" / name).read_text(encoding="utf8"))["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        out += [np.asarray(p[0], float)[:, :2] for p in polys]
    return out


def inside(name, lat, lon):
    lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
    hit = np.zeros(lat.shape, bool)
    for r in _rings(name):
        box = ((lon >= r[:, 0].min()) & (lon <= r[:, 0].max()) &
               (lat >= r[:, 1].min()) & (lat <= r[:, 1].max()))
        if not box.any():
            continue
        x, y = lon[box][:, None], lat[box][:, None]
        x1, y1 = r[:-1, 0], r[:-1, 1]
        x2, y2 = r[1:, 0], r[1:, 1]
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        hit[box] |= (np.sum(cross & (x < xi), axis=1) % 2) == 1
    return hit


def in_conus(lat, lon):
    return inside("states.json", lat, lon)


def coast_km(lat, lon):
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    t = np.linspace(0, 1, 11)[:, None]
    pts = np.concatenate([a + (b - a) * t for a, b in zip(ATLANTIC[:-1], ATLANTIC[1:])])
    dy = (lat[:, None] - pts[:, 0]) * 111
    dx = (lon[:, None] - pts[:, 1]) * 111 * np.cos(np.radians(lat))[:, None]
    return np.hypot(dx, dy).min(1)


def lake_fetch(lat, lon, wind_from):
    """Share of the 160 km upwind path that lies over a Great Lake."""
    lat, lon, w = np.broadcast_arrays(np.atleast_1d(lat), lon, np.nan_to_num(wind_from))
    near = (lat > 40) & (lat < 49.5) & (lon > -93) & (lon < -74)
    out = np.zeros(lat.shape)
    if near.any():
        la, lo, a = lat[near], lon[near], np.radians(w[near])
        d = np.arange(20, 161, 20)
        pla = la[:, None] + np.cos(a)[:, None] * d / 111
        plo = lo[:, None] + np.sin(a)[:, None] * d / (111 * np.cos(np.radians(la))[:, None])
        out[near] = inside("lakes.json", pla.ravel(), plo.ravel()).reshape(pla.shape).mean(1)
    return out
