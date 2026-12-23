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
SHORT_MODELS = ["gfs_hrrr", "gem_hrdps_continental"]
MODELS = SNOW_MODELS + DERIVED_MODELS + SHORT_MODELS

TRAIN_LEADS = [1, 3, 5]
THRESHOLDS = [0.1, 1.0, 3.0, 6.0, 12.0]  # inches in 24 hours
REGIMES = ["lake effect", "mountain", "marginal temperature", "coastal storm",
           "light cold (clipper)", "cold storm"]
