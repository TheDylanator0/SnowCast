import datetime as dt
import io
import re
import struct

import numpy as np
import pytest
from PIL import Image

from snowcast import cli, config, forecast, wpc

RUN = dt.datetime(2025, 1, 2, 0)
END = dt.datetime(2025, 1, 3, 12)
NOW = dt.datetime(2025, 1, 2, 5)
SPOT = (44.0, -93.0)


def grib(values, end, bits=8, percentile=False):
    """A file laid out like WPC's: whole numbers in a JPEG 2000 image, in hundredths."""
    def part(number, size, fields):
        b = bytearray(size)
        b[:5] = struct.pack(">IB", size, number)
        for at, data in fields.items():
            b[at:at + len(data)] = data
        return bytes(b)
    if bits:
        im = Image.fromarray(values.astype("u1") if bits == 8 else (values << (16 - bits)).astype("u2"))
        f = io.BytesIO()
        im.save(f, "JPEG2000", no_jp2=True)
        image = f.getvalue()
    else:
        image = b""
    stamp = struct.pack(">H5B", end.year, end.month, end.day, end.hour, 0, 0)
    return (b"HEADER\r\r\nGRIB" + bytes(12) + part(1, 21, {})
            + part(3, 81, {30: struct.pack(">II", wpc.SHAPE[1], wpc.SHAPE[0]), 64: b"\x40"})
            + part(4, 71, {7: struct.pack(">H", 10 if percentile else 9), 35 if percentile else 47: stamp})
            + part(5, 23, {9: struct.pack(">HfHHB", 40, 0.0, 0, 2, 16 if bits > 8 else bits)})
            + part(6, 6, {5: b"\xff"}) + part(7, 5 + len(image), {5: image}) + b"7777")


def serve(monkeypatch, chances, inches, run=RUN, end=END):
    """Publish one run and window with the same value at every point."""
    asked = []

    def fetch(name):
        asked.append(name)
        if f"{run:%Y%m%d%H}f{round((end - run).total_seconds() / 3600):03d}" not in name:
            raise wpc.Unavailable(name)
        return name.encode()

    def decode(raw):
        name = raw.decode()
        if m := re.match(r"psnow24_ge([\d.]+)_", name):
            return end, np.full(wpc.SHAPE, chances[float(m[1])])
        return end, np.full(wpc.SHAPE, inches[int(re.search(r"_(\d\d)pt_", name)[1])] / 39.3701)
    monkeypatch.setattr(wpc, "fetch", fetch)
    monkeypatch.setattr(wpc, "decode", decode)
    return asked


CHANCES = {0.1: 0.9, 1.0: 0.6, 2.0: 0.4, 4.0: 0.2, 6.0: 0.1, 12.0: 0.0}


def test_finds_the_grid_point():
    assert wpc.grid_index(20.191999, -121.554001) == (0, 0)
    assert wpc.grid_index(50.105547, -60.885558) == (1376, 2144)  # the grid's published far corner
    assert wpc.grid_index(21.3, -157.9) is None


def test_reads_both_image_depths_and_blank_maps():
    a = np.zeros(wpc.SHAPE, "i4")
    a[587, 1506] = 97
    end, got = wpc.decode(grib(a, END))
    assert end == END and np.isclose(got[587, 1506], 0.97) and got[0, 0] == 0
    a[587, 1506] = 1234
    end, got = wpc.decode(grib(a, END, bits=16, percentile=True))
    assert end == END and np.isclose(got[587, 1506], 12.34)
    assert not wpc.decode(grib(a, END, bits=0))[1].any()
    with pytest.raises(ValueError):
        wpc.decode(b"<html>not a map</html>")


def test_uses_the_newest_run_that_covers_the_day(monkeypatch):
    asked = serve(monkeypatch, CHANCES, {10: 0.05, 50: 1.5, 90: 4.0})
    got = wpc.at(*SPOT, [END, END + dt.timedelta(days=4)], NOW)
    assert list(got) == [END]
    chance, inches = got[END]
    assert np.allclose(chance[[0, 1, 3, 4]], [0.9, 0.6, 0.1, 0]) and 0.2 < chance[2] < 0.4
    assert inches[10] == 0 and np.isclose(inches[50], 1.5) and np.isclose(wpc.average(inches), 1.8)
    assert sum("2025010212" in n for n in asked) == 1  # one request shows the next run is not out yet
    n = len(asked)
    wpc.at(*SPOT, [END], NOW)
    assert len(asked) == n


def test_old_maps_are_deleted(tmp_path):
    wpc.DIR.mkdir()
    for n in ("psnow24_ge1_2024122500f036.grb", "psnow24_ge1_2025010200f036.grb", "notes.txt"):
        (wpc.DIR / n).write_text("x")
    wpc.tidy(NOW)
    assert sorted(f.name for f in wpc.DIR.iterdir()) == ["notes.txt", "psnow24_ge1_2025010200f036.grb"]


def test_odds_blend_only_on_days_wpc_covers(monkeypatch):
    ends = [END, END + dt.timedelta(days=1)]
    alone = np.array([[0.5, 0.2, 0.1, 0, 0], [np.nan] * 5])
    monkeypatch.setattr(forecast, "official", lambda *a: {END: (np.array([0.9, 0.6, 0.3, 0.1, 0]), {})})
    monkeypatch.setattr(forecast, "WPC_WEIGHT", 0.25)
    both = forecast.with_wpc(*SPOT, list(zip(ends, alone)))
    assert np.allclose(both[0][1], [0.6, 0.3, 0.15, 0.025, 0]) and np.isnan(both[1][1]).all()
    monkeypatch.setattr(forecast, "official", lambda *a: {})
    assert np.array_equal(forecast.with_wpc(*SPOT, list(zip(ends, alone)))[0][1], alone[0])


def test_an_outage_leaves_the_models_alone(monkeypatch):
    calls = []

    def fetch(name):
        calls.append(name)
        raise wpc.Down("offline")
    monkeypatch.setattr(wpc, "fetch", fetch)
    assert forecast.official(*SPOT, (END,)) == {} == forecast.official(*SPOT, (END,))
    assert len(calls) <= 1


def test_estimate_includes_wpc(monkeypatch):
    later = END + dt.timedelta(days=1)
    row = [0.9, 0.5, 0, 0, 0]
    monkeypatch.setattr(forecast, "totals", lambda lat, lon, ends: {e: (np.array([3.0]), np.array([2.0])) for e in ends})
    monkeypatch.setattr(forecast, "official", lambda *a: {END: (None, {10: 1.0, 50: 4.0, 90: 7.0})})
    monkeypatch.setattr(config, "WPC_WEIGHT", 0.2)
    out = cli.snowfall(*SPOT, [(END, row), (later, row)])
    assert out[2].split()[2] == "2.80" and out[3].split()[2] == "2.50"  # WPC does not cover the second day
    assert out[4].split()[:2] == ["Total", "5.30"]
    assert out[6].split() == ["WPC", "(in)", "Average", "10th", "50th", "90th"]
    assert out[7].split()[2:] == ["4.00", "1.00", "4.00", "7.00"] and len(out) == 8
