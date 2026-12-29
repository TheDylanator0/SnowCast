"""Which model runs forecasts are using now, and the ones saved on this computer."""
import datetime as dt
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from . import wpc
from .config import MODELS

URL = "https://api.open-meteo.com/data/{}/static/meta.json"
# Each model's display name, and what Open-Meteo calls its run information. The "seamless" models join
# several grids; this is the global one, which covers all five days.
SOURCES = {
    "gfs_seamless": ("GFS", "ncep_gfs013"),
    "ncep_nbm_conus": ("NBM", "ncep_nbm_conus"),
    "gem_seamless": ("GEM", "cmc_gem_gdps_15km"),
    "icon_seamless": ("ICON", "dwd_icon"),
    "ukmo_seamless": ("UKMET", "ukmo_global_deterministic_10km"),
    "jma_seamless": ("JMA", "jma_gsm"),
    "meteofrance_seamless": ("Meteo-France", "meteofrance_arpege_world025"),
    "cma_grapes_global": ("CMA GRAPES", "cma_grapes_global"),
    "ecmwf_ifs025": ("ECMWF IFS", "ecmwf_ifs025"),
    "ecmwf_aifs025_single": ("ECMWF AIFS", "ecmwf_aifs025_single"),
    "gfs_hrrr": ("HRRR", "ncep_hrrr_conus"),
    "gem_hrdps_continental": ("HRDPS", "cmc_gem_hrdps"),
    "ncep_rrfs_conus": ("RRFS", "ncep_rrfs_conus"),
}


def _latest(model):
    try:
        r = requests.get(URL.format(SOURCES[model][1]), timeout=15)
        r.raise_for_status()
        j = r.json()
        return tuple(dt.datetime.fromtimestamp(j[f"last_run_{k}_time"], dt.timezone.utc)
                     for k in ("initialisation", "availability"))
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None


def live():
    """[(name, (run time, time it became available) or None if unknown)], one per model."""
    with ThreadPoolExecutor(len(MODELS)) as pool:
        return [(SOURCES[m][0], found) for m, found in zip(MODELS, pool.map(_latest, MODELS))]


def saved():
    """[(run time, number of maps, bytes)] for the WPC runs on disk, newest first."""
    out = {}
    for f in wpc.DIR.glob("*.grb"):
        m = re.search(r"_(\d{10})f\d{3}\.grb$", f.name)
        if m:
            run = dt.datetime.strptime(m[1], "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
            n, size = out.get(run, (0, 0))
            out[run] = (n + 1, size + f.stat().st_size)
    return [(run, *out[run]) for run in sorted(out, reverse=True)]


def clear():
    """Delete the saved WPC maps, and nothing else. Returns (maps deleted, bytes freed, files that would not delete)."""
    count = freed = failed = 0
    for f in [*wpc.DIR.glob("*.grb"), *wpc.DIR.glob("*.grb.*.tmp")]:  # .tmp: left by an interrupted download
        try:
            size = f.stat().st_size
            f.unlink()
        except FileNotFoundError:
            continue
        except OSError:  # Windows will not delete a file another lookup is reading
            failed += 1
            continue
        count, freed = count + (f.suffix == ".grb"), freed + size
    return count, freed, failed
