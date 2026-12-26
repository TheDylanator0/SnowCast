import os
from pathlib import Path

PKG = Path(__file__).parent


def _data_dir():
    """SNOWCAST_HOME if set, data/ in a source checkout, otherwise ~/.snowcast."""
    if os.environ.get("SNOWCAST_HOME"):
        return Path(os.environ["SNOWCAST_HOME"])
    if (PKG.parent / "pyproject.toml").exists():
        return PKG.parent / "data"
    return Path.home() / ".snowcast"


DATA = _data_dir()
DATA.mkdir(parents=True, exist_ok=True)

# Models that publish snowfall directly.
SNOW_MODELS = ["gfs_seamless", "ncep_nbm_conus", "gem_seamless", "icon_seamless",
               "ukmo_seamless", "jma_seamless", "meteofrance_seamless", "cma_grapes_global"]
# Models whose archive has no snowfall: it is derived from precipitation + temperature.
DERIVED_MODELS = ["ecmwf_ifs025", "ecmwf_aifs025_single"]
# High-resolution models, usable at about one day of lead only.
SHORT_MODELS = ["gfs_hrrr", "gem_hrdps_continental", "ncep_rrfs_conus"]
MODELS = SNOW_MODELS + DERIVED_MODELS + SHORT_MODELS
# Share of its earned weight a model may use (1 if not listed). RRFS only became operational in late
# 2026 and has little snow history, so its few good or bad weeks should not count for much yet.
TRUST = {"ncep_rrfs_conus": 0.25}
# Extra weight for the leading global models at medium range: none at one day ahead, rising to this at
# three days and beyond. Doubling scored best on past storms; tripling gave most of the gain back.
MEDIUM_RANGE = {"ecmwf_ifs025": 2.0, "ecmwf_aifs025_single": 2.0, "gfs_seamless": 2.0}
# First full day in the forecast archive, for models that start later than the training data.
ARCHIVE_START = {"ncep_rrfs_conus": "2026-09-28"}

# Towns with ground at least this much higher (meters) within this distance also get odds for that high ground.
RIDGE_RISE = 300
RIDGE_KM = 16
# Share of the odds and snowfall estimates that comes from the Weather Prediction Center on the days it
# covers (the next three). Set from two winters of similar NWS forecasts: half made the odds worse.
WPC_WEIGHT = 0.2
# Snowfall totals are estimated for days whose chance of any snow is at least this.
TOTAL_CHANCE = 0.5
# The "seamless" GFS and GEM switch to HRRR and HRDPS at short range, which would count those twice in a
# plain average, so totals use the global versions.
TOTAL_MODELS = [{"gfs_seamless": "gfs_global", "gem_seamless": "gem_global"}.get(m, m) for m in MODELS]
# Models with temperatures aloft, which the Kuchera ratio needs. NBM only has surface data.
KUCHERA_MODELS = [m for m in TOTAL_MODELS if m != "ncep_nbm_conus"]
LEVELS = [1000, 950, 925, 900, 850, 800, 700, 600, 500]  # hPa; some models lack a few of these

TRAIN_LEADS = [1, 3, 5]
THRESHOLDS = [0.1, 1.0, 3.0, 6.0, 12.0]  # inches in 24 hours
REGIMES = ["lake effect", "mountain", "marginal temperature", "coastal storm",
           "light cold (clipper)", "cold storm"]
