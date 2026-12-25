import numpy as np

from snowcast import features, geo, model
from snowcast.config import MODELS, REGIMES, TRAIN_LEADS


def fake(n=9000, seed=0):
    """Model 0 doubles the snow, model 1 is unbiased and sharp, model 2 is noise."""
    r = np.random.default_rng(seed)
    true = np.where(r.random(n) < 0.4, r.gamma(1.0, 3.0, n), 0)
    x = np.full((n, len(MODELS)), np.nan)
    x[:, 0] = 2 * true * np.exp(r.normal(0, 0.4, n))
    x[:, 1] = true * np.exp(r.normal(0, 0.15, n))
    x[:, 2] = np.abs(r.normal(0, 4, n))
    a = np.column_stack([np.full(n, 20250101), np.full(n, 40.0), np.full(n, -95.0), np.full(n, 300.0),
                         r.choice(TRAIN_LEADS, n), np.full(n, -5.0), np.full(n, 5.0), np.full(n, 0.0), true, x])
    return model.split(a)


def test_learns_bias_and_trust():
    d = fake()
    beta, var = model.fit_bias(d)
    r = d["reg"][0]
    assert abs(beta[0, r, 0] ** 2 - 0.5) < 0.1  # halves the model that doubles snow
    assert abs(beta[0, r, 1] - 1) < 0.05
    assert var[0, r, 1] < var[0, r, 0] < var[0, r, 2]


def test_probabilities_are_ordered_and_calibrated():
    m = model.fit(fake())
    d = fake(seed=1)
    p = model.predict(m, d)
    assert np.all(np.diff(p, axis=1) <= 1e-12)
    assert ((p >= 0) & (p <= 1)).all()
    for j, t in enumerate([0.1, 1, 3, 6]):
        assert abs(p[:, j].mean() - (d["y"] >= t).mean()) < 0.03


def test_missing_models_are_tolerated():
    m, d = model.fit(fake()), fake(200, 2)
    d["x"][:, 1] = np.nan
    assert np.isfinite(model.predict(m, d)).all()
    d["x"][:] = np.nan
    assert np.isnan(model.predict(m, d)).all()  # no data means no number, not 0%


def test_windows_end_at_12z():
    times = [f"2025-01-0{1 + h // 24}T{h % 24:02d}:00" for h in range(72)]
    w = features.windows(times)
    assert [e for _, e in w] == ["2025-01-02", "2025-01-03"]
    assert times[w[0][0]][0].endswith("T13:00") and times[w[0][0]][-1] == "2025-01-02T12:00"


def test_total_reports_gaps():
    a = np.ones(24)
    assert features.total(a, slice(0, 24)) == 24
    a[:6] = np.nan
    assert np.isnan(features.total(a, slice(0, 24)))


def test_setups():
    def name(*v):
        return REGIMES[int(features.regime(*[np.array([x]) for x in v])[0])]
    assert name(43.45, -76.4, 100, -5, 4, 280) == "lake effect"
    assert name(43.45, -76.4, 100, -5, 4, 100) != "lake effect"
    assert name(39.6, -106, 2800, -8, 10, 270) == "mountain"
    assert name(42.3, -71.1, 10, -3, 20, 45) == "coastal storm"
    assert name(39, -90, 200, 0, 15, 90) == "marginal temperature"


def test_country_mask():
    assert list(geo.in_conus([39.7, 43.7, 27], [-105, -79.4, -90])) == [True, False, False]


def test_live_days_start_with_one_mostly_ahead(monkeypatch):
    import datetime as dt

    from snowcast import forecast
    base = dt.datetime(2025, 1, 1)
    times = [(base + dt.timedelta(hours=h)).isoformat(timespec="minutes") for h in range(24 * 8)]
    monkeypatch.setattr(forecast, "now", lambda: dt.datetime(2025, 1, 2, 4))
    w = forecast.live_windows(times)
    assert len(w) == 5 and w[0][1] == dt.datetime(2025, 1, 3, 12)
    leads = [x[2] for x in w]
    assert leads == sorted(leads) and abs(leads[0] - 20 / 24) < 1e-9


def test_allowance_is_checked_before_starting(monkeypatch, tmp_path):
    import time

    import pytest

    from snowcast import api
    monkeypatch.setattr(api, "DATA", tmp_path)
    api.require(1400)
    api._record(4000)
    api.require(500)
    with pytest.raises(api.BudgetError, match="Try again after"):
        api.require(1400)
    assert 3500 < api.ready_at(1400) - time.time() <= 3600


def test_training_leaves_room_for_lookups(monkeypatch, tmp_path):
    from snowcast import api
    monkeypatch.setattr(api, "DATA", tmp_path)
    api._record(390)

    class Stop(Exception):
        pass

    def waiting(_):
        raise Stop

    class Reply:
        status_code = 200

        def json(self):
            return {"ok": 1}
    monkeypatch.setattr(api.time, "sleep", waiting)
    monkeypatch.setattr(api._session, "get", lambda *a, **k: Reply())
    assert api.get("u", {}, 18) == [{"ok": 1}]
    import pytest
    with pytest.raises(Stop):
        api.get("u", {}, 18, wait=True)


def test_trust_setting_limits_a_model():
    from snowcast.config import MODELS, TRUST
    k, twin = MODELS.index("ncep_rrfs_conus"), MODELS.index("gfs_hrrr")
    assert TRUST["ncep_rrfs_conus"] == 0.25
    d = fake()
    d["x"][:, k] = d["x"][:, twin] = d["x"][:, 1]  # same skill, so only the setting differs
    beta, var = model.fit_bias(d)
    w = model.blend(d, beta, var)[3]
    assert np.allclose(w[:, k], 0.25 * w[:, twin]) and np.allclose(w.sum(1), 1)


def test_models_are_only_requested_once_archived():
    import datetime as dt

    from snowcast import collect
    assert "ncep_rrfs_conus" not in collect.archived(["gfs_hrrr", "ncep_rrfs_conus"], dt.date(2025, 1, 11))
    assert "ncep_rrfs_conus" in collect.archived(["gfs_hrrr", "ncep_rrfs_conus"], dt.date(2026, 11, 16))


def test_leading_global_models_count_more_at_medium_range():
    from snowcast.config import MODELS
    t = model.trust([0.5, 1, 2, 3, 5])
    assert np.allclose(t[:, MODELS.index("ecmwf_ifs025")], [1, 1, 1.5, 2, 2])
    assert np.allclose(t[:, MODELS.index("icon_seamless")], 1)
    assert np.allclose(t[:, MODELS.index("ncep_rrfs_conus")], 0.25)


def test_short_range_models_still_count_after_day_one():
    from snowcast.config import MODELS
    k = MODELS.index("gfs_hrrr")
    d = fake()
    d["x"][:, k] = np.where(d["lead"] == 1, d["x"][:, 1], np.nan)  # an archive for one day ahead only
    beta, var = model.fit_bias(d)
    assert np.isnan(var[1, :, k]).all()
    live = {n: v[:50].copy() for n, v in d.items()}
    live["lead"][:], live["x"][:, k] = 1.8, 1.0
    assert (model.blend(live, beta, var)[3][:, k] > 0).all()
    live["x"][:, k] = np.nan
    assert (model.blend(live, beta, var)[3][:, k] == 0).all()
