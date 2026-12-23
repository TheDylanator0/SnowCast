"""Observed 24-hour snowfall (ending 12Z) from NOAA's national snowfall analysis."""
import datetime as dt
import os
import threading

import netCDF4
import numpy as np
import requests

from .config import DATA

URL = "https://www.nohrsc.noaa.gov/snowfall_v2/data/{:%Y%m}/sfav2_CONUS_24h_{:%Y%m%d}12.nc"
DIR = DATA / "obs"
DIR.mkdir(parents=True, exist_ok=True)


def day(d: dt.date):
    """850x1500 grid in inches (NaN = no data), or None when not published."""
    f = DIR / f"{d:%Y%m%d}.npz"
    if not f.exists():
        r = requests.get(URL.format(d, d), timeout=90)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        with netCDF4.Dataset("obs", memory=r.content) as n:
            a = np.ma.filled(n["Data"][:].astype("f4"), np.nan)
            if n["lat"][0] > n["lat"][-1]:
                a = a[::-1]
        a = np.where(np.isfinite(a) & (a >= 0), np.round(a * 39.3701 * 100), -1).astype("i2")
        tmp = DIR / f"{f.stem}-{threading.get_ident()}.tmp.npz"
        np.savez_compressed(tmp, a=a)
        os.replace(tmp, f)  # never leave a half-written file for another reader
    a = np.load(f)["a"].astype("f4") / 100
    a[a < 0] = np.nan
    return a


def at(d, lat, lon):
    g = day(d)
    if g is None:
        return np.full(np.shape(lat), np.nan)
    i = np.clip(np.round((np.asarray(lat) - 21.02) / 0.04).astype(int), 0, 849)
    j = np.clip(np.round((np.asarray(lon) + 125.98) / 0.04).astype(int), 0, 1499)
    return g[i, j]
