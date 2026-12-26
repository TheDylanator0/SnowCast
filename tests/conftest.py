import pytest

from snowcast import forecast, wpc


@pytest.fixture(autouse=True)
def no_wpc(monkeypatch, tmp_path):
    """Tests never contact WPC or touch its saved maps. By default it looks unreachable."""
    def fetch(name):
        raise wpc.Down("offline")
    monkeypatch.setattr(wpc, "fetch", fetch)
    monkeypatch.setattr(wpc, "DIR", tmp_path / "wpc")
    forecast.official.cache_clear()
    wpc.point.cache_clear()
