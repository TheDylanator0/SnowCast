import sys

import pytest
import requests

from snowcast import cli, config, runs, wpc


def save(*names):
    wpc.DIR.mkdir(parents=True, exist_ok=True)
    for n in names:
        (wpc.DIR / n).write_bytes(b"x" * 1000)


def reply(monkeypatch, down=()):
    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return dict(last_run_initialisation_time=1798545600, last_run_availability_time=1798565220)

    def get(url, **k):
        if down == "all" or any(d in url for d in down):
            raise requests.ConnectionError
        return R()
    monkeypatch.setattr(runs.requests, "get", get)


def test_every_model_has_a_source():
    assert set(runs.SOURCES) == set(config.MODELS)


def test_lists_live_and_saved_runs(monkeypatch):
    reply(monkeypatch, down=["jma_gsm"])
    save("psnow24_ge1_2026122900f036.grb", "psnow24_ge2_2026122900f036.grb", "psnow24_ge1_2026122812f048.grb")
    text, ok = cli.list_models()
    lines = [line.split() for line in text.splitlines()]
    assert ok
    assert ["JMA", "unknown"] in lines
    assert any(line[:4] == ["GFS", "Tue", "12/29", "12Z"] for line in lines)
    assert [line[2:5] for line in lines if line[:1] == ["WPC"]] == [["12/29", "00Z", "2"], ["12/28", "12Z", "1"]]


def test_offline_still_lists_saved_runs(monkeypatch):
    reply(monkeypatch, down="all")
    save("psnow24_ge1_2026122900f036.grb")
    text, ok = cli.list_models()
    assert not ok and "not responding" in text and "12/29 00Z" in text


def test_clear_deletes_only_saved_maps():
    save("psnow24_ge1_2026122900f036.grb", "psnow24_ge2_2026122900f036.grb.12-34.tmp", "notes.txt")
    text, ok = cli.clear()
    assert ok and "Cleared 1 " in text
    assert [f.name for f in wpc.DIR.iterdir()] == ["notes.txt"]
    assert cli.clear() == ("No saved model runs to clear.", True)


def test_clear_reports_files_in_use(monkeypatch):
    save("psnow24_ge1_2026122900f036.grb")

    def locked(self, *a, **k):
        raise PermissionError
    monkeypatch.setattr(type(wpc.DIR), "unlink", locked)
    text, ok = cli.clear()
    assert not ok and "1 could not be deleted" in text


@pytest.mark.parametrize("typed, expected", [
    (["models"], "list"), (["Clear"], "clear"), (["Clear", "Lake", "IA"], "Clear Lake IA")])
def test_commands_do_not_shadow_towns(monkeypatch, capsys, typed, expected):
    monkeypatch.setattr(cli, "COMMANDS", {"models": lambda: ("list", True), "clear": lambda: ("clear", True)})
    monkeypatch.setattr(cli, "answer", lambda text: (text, True))
    monkeypatch.setattr(sys, "argv", ["snow", *typed])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 0 and capsys.readouterr().out.strip() == expected
