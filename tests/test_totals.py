import datetime as dt

import numpy as np

from snowcast import api, cli, features, forecast
from snowcast.config import KUCHERA_MODELS, LEVELS, TOTAL_MODELS

DAY = slice(0, 24)
END = dt.datetime(2025, 1, 2, 12)
LIKELY, UNLIKELY = [0.5, 0.2, 0, 0, 0], [0.49, 0.2, 0, 0, 0]


def hourly(temp=-10.0, sp=1010.0, liquid=0.254):
    """Every model: 0.24 inches of liquid in a day, one temperature from the ground up."""
    h = {}
    for m in TOTAL_MODELS:
        h[f"snowfall_water_equivalent_{m}"] = np.full(24, liquid)
        if m in KUCHERA_MODELS:
            h[f"temperature_2m_{m}"], h[f"surface_pressure_{m}"] = np.full(24, temp), np.full(24, sp)
            h.update({f"temperature_{p}hPa_{m}": np.full(24, temp) for p in LEVELS})
    return h


def run(h):
    return features.raw_totals(lambda m, v: h.get(f"{v}_{m}"), DAY)


def test_kuchera_ratio():
    r = features.kuchera_ratio(np.array([-1.99, -9.99, 0.01, 10.0, np.nan]))
    assert np.allclose(r[:4], [12, 20, 8, 0]) and np.isnan(r[4])


def test_totals_by_model():
    k, t = run(hourly())
    assert np.allclose(t, 2.4)
    assert np.isfinite(k).sum() == 12 and np.isnan(k[TOTAL_MODELS.index("ncep_nbm_conus")])
    assert np.allclose(k[np.isfinite(k)], 0.24 * 20.01)


def test_warm_layer_counts_only_above_ground():
    h = hourly(sp=840.0)
    h["temperature_850hPa_gfs_global"][:] = 5.0  # underground here
    h["temperature_700hPa_icon_seamless"][:] = 0.01
    k, _ = run(h)
    assert np.isclose(k[TOTAL_MODELS.index("gfs_global")], 0.24 * 20.01)
    assert np.isclose(k[TOTAL_MODELS.index("icon_seamless")], 0.24 * 8)


def test_negative_noise_is_not_snow():
    h = hourly(liquid=-0.01)
    k, t = run(h)
    assert np.nanmax(np.abs(k)) == 0 and np.abs(t).max() == 0


def test_short_range_models_are_not_counted_twice():
    assert len(set(TOTAL_MODELS)) == 13 and not {"gfs_seamless", "gem_seamless"} & set(TOTAL_MODELS)


def test_models_without_data_do_not_participate():
    h = hourly()
    h["snowfall_water_equivalent_gfs_hrrr"][:] = np.nan
    for p in LEVELS:
        h[f"temperature_{p}hPa_jma_seamless"][:] = np.nan
    k, t = run(h)
    assert np.isfinite(k).sum() == 10 and np.isfinite(t).sum() == 12


def test_forecast_averages_the_models(monkeypatch):
    h = {k: v.tolist() for k, v in hourly().items()}
    h["snowfall_water_equivalent_gfs_global"] = [0.0] * 24
    h["time"] = [(dt.datetime(2025, 1, 1, 13) + dt.timedelta(hours=i)).isoformat(timespec="minutes") for i in range(24)]
    monkeypatch.setattr(forecast, "download", lambda *a: (h, 200.0))
    k, t = forecast.totals(44, -93, [END])[END]
    assert (len(k), len(t)) == (12, 13)
    assert np.isclose(k.mean(), 0.24 * 20.01 * 11 / 12) and np.isclose(t.mean(), 2.4 * 12 / 13)
    assert k.min() == 0 and np.isclose(t.max(), 2.4)


def test_only_likely_days_get_a_total(monkeypatch):
    asked = []

    def totals(lat, lon, ends):
        asked.append(ends)
        return {e: (np.array([1.0, 3.0, 5.0]), np.array([0.5, 3.5])) for e in ends}
    monkeypatch.setattr(forecast, "totals", totals)
    assert cli.snowfall(44, -93, [(END, UNLIKELY), (END, [np.nan] * 5)]) == [] and not asked
    later = END + dt.timedelta(days=1)
    one = cli.snowfall(44, -93, [(END, LIKELY), (later, UNLIKELY)])
    assert asked == [[END]] and len(one) == 3
    assert one[2].split()[2:] == ["2.50", "3.00", "1.00-5.00", "3", "2.00", "0.50-3.50", "2"]
    two = cli.snowfall(44, -93, [(END, LIKELY), (later, LIKELY)])
    assert two[-1].split() == ["Total", "5.00", "6.00", "4.00"]


def test_odds_survive_a_failed_total(monkeypatch):
    def totals(*a):
        raise api.BudgetError("Try later.")
    monkeypatch.setattr(forecast, "totals", totals)
    assert "could not be loaded. Try later." in cli.snowfall(44, -93, [(END, LIKELY)])[1]
