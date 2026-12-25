"""Turn hourly model output into 24-hour (12Z-12Z) snow estimates and a weather setup."""
import numpy as np

from .config import DERIVED_MODELS, KUCHERA_MODELS, LEVELS, MODELS, REGIMES, TOTAL_MODELS
from .geo import coast_km, lake_fetch


def windows(times):
    """Slices of hourly data covering whole 13Z..12Z windows, with their ending date string."""
    out = []
    for i, t in enumerate(times):
        if t.endswith("T13:00") and i + 24 <= len(times):
            out.append((slice(i, i + 24), times[i + 23][:10]))
    return out


def arr(hourly, key):
    v = hourly.get(key)
    return None if v is None else np.array([np.nan if x is None else x for x in v], float)


def total(a, s):
    """24 h sum; missing if more than 3 hours are missing."""
    if a is None or np.isfinite(a[s]).sum() < 21:
        return np.nan
    return np.nansum(a[s])


def snow_fraction(t):
    return np.clip((2.0 - t) / 2.0, 0, 1)


def ratio(t):
    """Snow-to-liquid ratio by surface temperature (C)."""
    return np.clip(9 - 0.7 * t, 6, 16)


def summarize(series, s):
    """series(model, var) -> hourly array or None. Returns (snow inches by model, temp, qpf mm, wind)."""
    temp, qpf, wind = np.nan, np.nan, np.nan
    for m in DERIVED_MODELS:
        p, t = series(m, "precipitation"), series(m, "temperature_2m")
        if not np.isfinite(total(p, s)) or t is None:
            continue
        w = np.nan_to_num(p[s]) + 0.01
        temp = np.nansum(w * np.nan_to_num(t[s], nan=np.nanmean(t[s]))) / w.sum()
        qpf = total(p, s)
        d = series(m, "wind_direction_10m")
        if d is not None and np.isfinite(d[s]).any():
            r = np.radians(d[s])
            wind = np.degrees(np.arctan2(np.nansum(np.sin(r)), np.nansum(np.cos(r)))) % 360
        break
    x = np.full(len(MODELS), np.nan)
    for k, m in enumerate(MODELS):
        if m in DERIVED_MODELS:
            p, t = series(m, "precipitation"), series(m, "temperature_2m")
            if t is not None and np.isfinite(total(p, s)):
                x[k] = np.nansum(p[s] * snow_fraction(t[s]) * ratio(t[s])) / 25.4
        else:
            cm = total(series(m, "snowfall"), s)
            # Open-Meteo snowfall is 0.7 cm per mm of liquid; swap in a temperature-based ratio.
            x[k] = cm / 0.7 * ratio(temp if np.isfinite(temp) else -2) / 25.4
    return x, temp, qpf, wind


def kuchera_ratio(warmest):
    """Snow-to-liquid ratio from the warmest temperature (C) between the ground and 500 hPa."""
    d = -1.99 - warmest  # the formula pivots at 271.16 K
    return np.maximum(12 + np.where(d < 0, 2 * d, d), 0)


def warmest_aloft(series, m):
    """Hourly warmest temperature from the ground to 500 hPa, ignoring levels below ground."""
    ground, sp = series(m, "temperature_2m"), series(m, "surface_pressure")
    if ground is None or sp is None:
        return None
    column, aloft = [ground], np.zeros(len(ground), bool)
    for p in LEVELS:
        t = series(m, f"temperature_{p}hPa")
        if t is not None:
            t = np.where(p < sp, t, np.nan)
            aloft |= np.isfinite(t)
            column.append(t)
    return np.where(aloft & np.isfinite(ground), np.fmax.reduce(column), np.nan)


def raw_totals(series, s):
    """24-hour snowfall in inches by model, uncorrected: (Kuchera, 10:1). NaN where a model has no data."""
    kuchera, ten = np.full(len(TOTAL_MODELS), np.nan), np.full(len(TOTAL_MODELS), np.nan)
    for k, m in enumerate(TOTAL_MODELS):
        liquid = series(m, "snowfall_water_equivalent")  # mm
        if liquid is None:
            continue
        liquid = np.maximum(liquid, 0)  # packing noise can leave tiny negatives; NaN stays NaN
        ten[k] = total(liquid, s) * 10 / 25.4
        warmest = warmest_aloft(series, m) if m in KUCHERA_MODELS else None
        if warmest is not None:
            # Dry hours need no ratio, so a missing temperature there does not matter.
            kuchera[k] = total(np.where(liquid == 0, 0, liquid * kuchera_ratio(warmest)), s) / 25.4
    return kuchera, ten


def regime(lat, lon, elev, temp, qpf, wind):
    lat, lon, elev, temp, qpf, wind = map(np.asarray, (lat, lon, elev, temp, qpf, wind))
    lake = (lake_fetch(lat, lon, wind) >= 0.3) & (temp < 0.5) & (qpf < 10) & np.isfinite(wind)
    r = np.full(lat.shape, REGIMES.index("cold storm"))
    r[qpf < 8] = REGIMES.index("light cold (clipper)")
    r[(qpf >= 8) & (coast_km(lat, lon) < 250)] = REGIMES.index("coastal storm")
    r[temp > -1.5] = REGIMES.index("marginal temperature")
    r[(elev > 1200) & (lon < -102)] = REGIMES.index("mountain")
    r[lake] = REGIMES.index("lake effect")
    return r
