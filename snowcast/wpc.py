"""Snow probabilities and percentiles from the Weather Prediction Center (WPC), for the next three days.

WPC publishes these as GRIB2 maps, twice a day. One small map holds one threshold or percentile for
one 24-hour window, so every map needed is downloaded once and reused for later lookups.
"""
import datetime as dt
import functools
import io
import os
import re
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

from .config import DATA, THRESHOLDS

URL = "https://ftp.wpc.ncep.noaa.gov/pwpf/conus_2.5km/2.5kmpwpf_24hr/"
DIR = DATA / "wpc"
CHANCES = {0.1: ".1", 1.0: "1", 2.0: "2", 4.0: "4", 6.0: "6", 12.0: "12.0"}  # inches: how file names spell it
PERCENTILES = [10, 50, 90]
RUNS = 4  # how many runs to look back through; WPC keeps about two days of them
SHAPE = (1377, 2145)
RADIUS, SPACING = 6371200.0, 2539.703  # meters
CORNER, LEVEL_LON, LEVEL_LAT = (20.191999, 238.445999), 265.0, 25.0


class Unavailable(RuntimeError):
    """WPC has no complete map for that run and day."""


class Down(RuntimeError):
    """WPC's server is not answering, so there is no point asking for other maps."""


def grid_index(lat, lon):
    """Row and column of the nearest point on WPC's map (a Lambert projection), or None if it is off the map."""
    n = np.sin(np.radians(LEVEL_LAT))

    def xy(la, lo):
        t = n * np.radians((lo - LEVEL_LON + 180) % 360 - 180)
        r = (RADIUS * np.cos(np.radians(LEVEL_LAT)) / n
             * (np.tan(np.pi / 4 + np.radians(LEVEL_LAT) / 2) / np.tan(np.pi / 4 + np.radians(la) / 2)) ** n)
        return r * np.sin(t), -r * np.cos(t)

    (x0, y0), (x, y) = xy(*CORNER), xy(lat, lon)
    i, j = int(round((y - y0) / SPACING)), int(round((x - x0) / SPACING))
    return (i, j) if 0 <= i < SHAPE[0] and 0 <= j < SHAPE[1] else None


def signed(v):
    return -(v & 0x7FFF) if v & 0x8000 else v


def decode(raw):
    """(window end, map) from one GRIB2 file holding a single JPEG 2000 field on WPC's grid."""
    i = raw.find(b"GRIB")
    if i < 0:
        raise ValueError("not a GRIB file")
    i, part = i + 16, {}
    while raw[i:i + 4] != b"7777":
        size, number = struct.unpack(">IB", raw[i:i + 5])
        if size < 5:
            raise ValueError("damaged GRIB file")
        part[number] = raw[i:i + size]
        i += size
    grid, product, packing = part[3], part[4], part[5]
    nx, ny = struct.unpack(">II", grid[30:38])
    kind = struct.unpack(">H", packing[9:11])[0]
    if (ny, nx) != SHAPE or grid[64] != 0x40 or kind != 40 or part[6][5] != 255:
        raise ValueError("WPC changed its map format")
    base, = struct.unpack(">f", packing[11:15])
    two, ten = (signed(v) for v in struct.unpack(">HH", packing[15:19]))
    bits = packing[19]
    if bits:
        with Image.open(io.BytesIO(part[7][5:])) as im:
            wide = im.mode.startswith("I;16")
            a = np.asarray(im).astype("i4")
        if wide:
            a >>= 16 - bits  # Pillow stretches these to fill 16 bits
    else:
        a = np.zeros(SHAPE, "i4")  # the same value everywhere, usually no snow at all
    # The window's end follows the percentile (template 4.10) or the threshold (4.9).
    at = {9: 47, 10: 35}[struct.unpack(">H", product[7:9])[0]]
    end = dt.datetime(*struct.unpack(">H5B", product[at:at + 7]))
    return end, (base + a.reshape(SHAPE) * 2.0 ** two) / 10.0 ** ten


def names(run, hours):
    """File names for one run and window, keyed by ("chance", inches) or ("inches", percentile)."""
    tail = f"{run:%Y%m%d%H}f{hours:03d}.grb"
    out = {("chance", t): f"psnow24_ge{s}_{tail}" for t, s in CHANCES.items()}
    return out | {("inches", q): f"2.5kmprcntil_24hsnow_{q:02d}pt_{tail}" for q in PERCENTILES}


def fetch(name):
    """One map's bytes, from disk if an earlier lookup saved it."""
    f = DIR / name
    try:
        return f.read_bytes()
    except OSError:
        pass
    try:
        r = requests.get(URL + name, timeout=(5, 20))
    except requests.RequestException as e:
        raise Down("WPC did not answer.") from e
    if r.status_code >= 500 or r.status_code in (403, 429):
        raise Down("WPC is not taking requests.")
    if r.status_code != 200 or b"GRIB" not in r.content[:200] or not r.content.rstrip().endswith(b"7777"):
        raise Unavailable(name)
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{name}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_bytes(r.content)
    os.replace(tmp, f)  # never leave a half-written file for another lookup
    return r.content


def tidy(now):
    """Delete saved maps from runs too old to be used again."""
    for f in DIR.glob("*.grb"):
        m = re.search(r"_(\d{10})f\d{3}\.grb$", f.name)
        if m and dt.datetime.strptime(m[1], "%Y%m%d%H") < now - dt.timedelta(days=3):
            f.unlink(missing_ok=True)


def runs(now):
    """The latest runs, newest first. WPC names the 00Z run hours early, so the next one is tried too."""
    t = now.replace(hour=now.hour // 12 * 12, minute=0, second=0, microsecond=0) + dt.timedelta(hours=12)
    return [t - dt.timedelta(hours=12 * k) for k in range(RUNS)]


@functools.lru_cache(maxsize=None)
def point(run, end, where):
    """Every value WPC has at one grid point for one run and window, or None if that run is not complete."""
    hours = round((end - run).total_seconds() / 3600)
    if not 24 <= hours <= 72:
        return None

    def value(name):
        valid, a = decode(fetch(name))
        if valid != end:
            raise ValueError("WPC map is for another day")
        return float(a[where])

    files = names(run, hours)
    first, *rest = files
    try:
        out = {first: value(files[first])}  # one request is enough to learn that a run is not out yet
        with ThreadPoolExecutor(4) as pool:
            return out | dict(zip(rest, pool.map(lambda k: value(files[k]), rest)))
    except (Unavailable, ValueError, KeyError, IndexError, OSError, struct.error):
        return None


def summary(v):
    """(chance of each Snowcast threshold, {percentile: inches}) from the values at one point."""
    p = np.minimum.accumulate(np.clip([v["chance", t] for t in CHANCES], 0, 1))
    # WPC has no 3-inch map, so that chance is read between its 2- and 4-inch ones.
    chance = np.interp(np.sqrt(THRESHOLDS), np.sqrt(list(CHANCES)), p)
    # Percentile maps are in meters, in steps of up to 0.1 inch, so less than that is no snow.
    inches = np.maximum.accumulate([v["inches", q] * 39.3701 for q in PERCENTILES])
    return chance, {q: float(x) if x >= 0.1 else 0.0 for q, x in zip(PERCENTILES, inches)}


def average(inches):
    """Average snowfall implied by the 10th, 50th and 90th percentiles (Swanson's rule)."""
    return 0.3 * inches[10] + 0.4 * inches[50] + 0.3 * inches[90]


def at(lat, lon, ends, now):
    """{window end: summary} for one place, each from the newest run that covers the day.

    Days WPC does not cover are left out. Raises Down when WPC cannot be reached.
    """
    where = grid_index(lat, lon)
    if where is None:
        return {}
    out = {}
    for end in ends:
        found = next(filter(None, (point(run, end, where) for run in runs(now))), None)
        if found:
            out[end] = summary(found)
    tidy(now)
    return out
