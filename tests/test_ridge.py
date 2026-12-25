import datetime as dt

import numpy as np

from snowcast import api, cli, forecast

END = dt.datetime(2025, 1, 2, 12)
PEAK = dict(lat=35.6, lon=-83.5, feet=6283.0, town_feet=1798.0, miles=8.6, bearing=350.0)


def terrain(monkeypatch, tmp_path, height):
    """Serve elevations from height(km north of town, km east of town)."""
    asked = []
    monkeypatch.setattr(forecast, "DATA", tmp_path)

    def get(url, params, cost):
        la, lo = (np.array(params[k].split(","), float) for k in ("latitude", "longitude"))
        assert cost == len(la) == 50  # the service charges for every point
        asked.append(cost)
        return [{"elevation": [height((a - 35) * 111.2, (b + 83) * 111.2 * np.cos(np.radians(35))) for a, b in zip(la, lo)]}]
    monkeypatch.setattr(api, "get", get)
    return asked


def test_finds_the_ridge_and_its_direction(monkeypatch, tmp_path):
    asked = terrain(monkeypatch, tmp_path, lambda n, e: 500 + 100 * max(e, 0))  # rises to the east
    g = forecast.high_ground(35, -83)
    assert g["feet"] - g["town_feet"] > 4000 and 8 < g["miles"] <= 10
    assert abs(g["bearing"] - 90) < 30 and g["lon"] > -83
    assert forecast.high_ground(35, -83) == g and len(asked) == 1  # the second lookup is free


def test_flat_or_unknown_land_has_no_ridge(monkeypatch, tmp_path):
    terrain(monkeypatch, tmp_path, lambda n, e: 500 + 15 * max(e, 0))  # 240 m of rise is not a mountain
    assert forecast.high_ground(35, -83) is None
    terrain(monkeypatch, tmp_path, lambda n, e: None)
    assert forecast.high_ground(36, -83) is None


def show(monkeypatch, ground, row):
    asked = []
    monkeypatch.setattr(forecast, "high_ground", lambda *a: ground)
    monkeypatch.setattr(forecast, "odds", lambda *a: asked.append(a) or [(END, row)])
    monkeypatch.setattr(forecast, "totals", lambda lat, lon, ends: asked.append((lat, lon)) or {END: (np.array([1.0, 5.0]), np.array([2.0]))})
    return cli.ridge(35.4, -83.4), asked


def test_ridge_odds_are_shown_for_mountain_towns_only(monkeypatch):
    out, asked = show(monkeypatch, PEAK, [0.8, 0.5, 0.1, 0, 0])
    assert out[1] == "Nearby high ground: 6,300 ft, 9 mi north (town: 1,800 ft)"
    assert "80%" in out[3] and asked == [(35.6, -83.5)] * 2  # odds and totals, both for the ridge
    assert out[-1].split()[2:] == ["2.50", "3.00", "1.00-5.00", "2", "2.00", "2.00-2.00", "1"]
    out, asked = show(monkeypatch, PEAK, [0.3, 0.1, 0, 0, 0])
    assert len(out) == 4 and len(asked) == 1  # too unlikely for a total
    assert show(monkeypatch, None, None) == ([], [])


def test_unlikely_ridge_snow_takes_one_line(monkeypatch):
    out, _ = show(monkeypatch, PEAK, [0.05, 0, 0, 0, 0])
    assert len(out) == 2 and "also unlikely" in out[1]


def test_town_odds_survive_a_failed_ridge(monkeypatch):
    def fail(*a):
        raise api.BudgetError("Try later.")
    monkeypatch.setattr(forecast, "high_ground", fail)
    assert "could not be loaded. Try later." in cli.ridge(35, -83)[1]
