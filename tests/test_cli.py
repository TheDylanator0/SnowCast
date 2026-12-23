from snowcast import cli, places


def test_reads_places():
    assert places.readings("denver co")[0] == ("denver", "Colorado")
    assert places.readings("Oswego, NY") == [("Oswego", "New York")]
    assert places.readings("charleston west virginia")[0] == ("charleston", "West Virginia")
    assert places.readings("13126") == [("13126", None)]
    assert places.readings("Washington") == [("Washington", None)]


def test_headline_matches_the_odds():
    low, high = [0.02, 0, 0, 0, 0], [0.85, 0.4, 0.1, 0.01, 0]
    assert "unlikely" in cli.headline([("Wed", low)])
    h = cli.headline([("Wed", low), ("Thu", high)])
    assert "very likely Thu (85%)" in h and "40%" in h


def test_unknown_place(monkeypatch):
    monkeypatch.setattr(places, "search", lambda t: [])
    text, ok = cli.answer("zzzz")
    assert not ok and "No place" in text


def reply(monkeypatch, results):
    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": results}
    monkeypatch.setattr(places.requests, "get", lambda *a, **k: R())


def town(name, state, lat, lon, pop):
    return dict(name=name, admin1=state, latitude=lat, longitude=lon, population=pop, feature_code="PPL")


def test_prefers_the_largest_town_and_explains_uncovered_ones(monkeypatch):
    reply(monkeypatch, [town("Springfield", "Oregon", 44, -123, 60000), town("Springfield", "Missouri", 37, -93, 170000)])
    assert places.search("Springfield")[0]["name"] == "Springfield, Missouri"
    reply(monkeypatch, [town("Honolulu", "North Carolina", 35, -77, 0), town("Honolulu", "Hawaii", 21, -158, 350000)])
    text, ok = cli.answer("Honolulu")
    assert not ok and "outside the lower 48" in text


def test_bundled_model_gives_ordered_odds(monkeypatch):
    import datetime as dt

    import numpy as np

    from snowcast import forecast, model
    monkeypatch.setattr(model, "PATH", model.DATA / "missing.json")
    monkeypatch.setattr(forecast, "now", lambda: dt.datetime(2025, 1, 2, 4))
    times = [(dt.datetime(2025, 1, 1) + dt.timedelta(hours=h)).isoformat(timespec="minutes") for h in range(192)]
    h = {"time": times}
    for models, names in forecast.GROUPS:
        for m in models:
            for v in names:
                h[f"{v}_{m}"] = [dict(snowfall=0.3, precipitation=0.4, temperature_2m=-4, wind_direction_10m=90)[v]] * 192
    h["snowfall_cma_grapes_global"] = [0.06] * 192  # this model runs about five times too low
    monkeypatch.setattr(forecast, "download", lambda *a: (h, 200.0))
    rows = forecast.odds(44.0, -93.0)
    assert len(rows) == 5
    assert rows[0][1][0] > 0.9 and np.all(np.diff(rows[0][1]) <= 0)
