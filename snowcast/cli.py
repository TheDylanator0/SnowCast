"""The `snow` command."""
import argparse
import datetime as dt
import sys

import requests

from . import __version__, api, places


def pct(p):
    return "<1%" if p < 0.01 else ">99%" if p > 0.99 else f"{p:.0%}"


def day_name(end):
    """Forecast days are named for the morning they start."""
    d = (end - dt.timedelta(days=1)).replace(tzinfo=dt.timezone.utc).astimezone()
    return f"{d:%a} {d.month}/{d.day}"


def headline(days):
    """days: [(name, odds by threshold)]"""
    name, p = max(days, key=lambda d: d[1][0])
    if p[0] < 0.1:
        return "Snow is unlikely over the next five days."
    word = ("very likely" if p[0] >= 0.8 else "likely" if p[0] >= 0.6 else
            "a toss-up" if p[0] >= 0.4 else "possible")
    return f"Snow is {word} {name} ({pct(p[0])}). Chance of an inch or more: {pct(p[1])}."


def snowfall(lat, lon, rows):
    """Lines estimating the snowfall on each day that is likely enough to snow."""
    from . import forecast
    from .config import TOTAL_CHANCE
    ends = [end for end, row in rows if row[0] >= TOTAL_CHANCE]
    if not ends:
        return []
    try:
        found = forecast.totals(lat, lon, ends)
    except RuntimeError as e:  # includes BudgetError; the odds are still worth showing
        return ["", f"Snowfall totals could not be loaded. {e}"]
    if not found:
        return ["", "No model has snowfall totals for this place right now."]

    def line(name, kuchera, ten, nk="", nt=""):
        return (f"{name:<10}{(kuchera + ten) / 2:>7.2f} in{kuchera:>9.2f} in{nk:>8}{ten:>9.2f} in{nt:>8}")

    out = ["", f"{'Snowfall':<10}{'Estimate':>10}{'Kuchera':>12}{'Models':>8}{'10:1':>12}{'Models':>8}"]
    out += [line(day_name(end), k, t, nk, nt) for end, (k, nk, t, nt) in sorted(found.items())]
    if len(found) > 1:
        out.append(line("Total", sum(v[0] for v in found.values()), sum(v[2] for v in found.values())))
    return out + ["Estimate is the average of the Kuchera and 10:1 figures."]


def answer(text):
    """Returns (message, ok)."""
    from . import forecast
    try:
        hits = places.search(text)
    except places.OutsideArea as e:
        return f"{e} is outside the lower 48 states, which is all Snowcast covers.", False
    except requests.RequestException:
        return "Place lookup is not responding. Check your internet connection and try again.", False
    if not hits:
        return f'No place in the lower 48 matches "{text}". Try a town and state, such as: snow Denver CO', False
    h = hits[0]
    try:
        rows = forecast.odds(h["lat"], h["lon"])
    except api.BudgetError as e:
        return str(e), False
    except RuntimeError as e:
        return f"The forecast could not be loaded. {e}", False
    days = [(day_name(end), row) for end, row in rows if row[0] == row[0]]
    if not days:
        return f"No model data is available for {h['name']} right now.", False
    out = [h["name"], headline(days), "", f"{'':<10}{'Any':>6}{'1 in+':>8}{'3 in+':>8}{'6 in+':>8}{'12 in+':>8}"]
    out += [f"{n:<10}{pct(r[0]):>6}" + "".join(f"{pct(v):>8}" for v in r[1:]) for n, r in days]
    out += snowfall(h["lat"], h["lon"], rows)
    if places.is_bare_name(text):
        town = h["name"].split(",")[0]
        others = [x["name"] for x in hits[1:] if x["name"].split(",")[0] == town][:3]
        if others:
            out += ["", "Not the one? Add the state. Also found: " + "; ".join(others)]
    return "\n".join(out), True


def train():
    from . import collect, evaluate, model
    collect.download()
    collect.download_obs()
    d = model.split(collect.table())
    rows = evaluate.report(d)
    model.save(model.fit(d), dict(rows=len(d["y"]), last=int(d["date"].max()), scores=rows))
    print(f"Model trained and saved to {model.PATH}")


def main():
    ap = argparse.ArgumentParser(
        prog="snow", description="Chance of snow for a place in the lower 48, from 13 bias-corrected weather models.",
        epilog="examples:  snow Denver CO   |   snow 13126   |   snow \"Coeur d'Alene, ID\"")
    ap.add_argument("place", nargs="*", help="town and state, town alone, or ZIP code")
    ap.add_argument("--train", action="store_true",
                    help="download any new past-storm data and retrain (the first run takes an hour or more)")
    ap.add_argument("--version", action="version", version=f"snowcast {__version__}")
    a = ap.parse_args()
    if a.train:
        try:
            return train()
        except ModuleNotFoundError as e:
            sys.exit(f"Training needs the extra package {e.name}. From the Snowcast folder, run: pip install \".[train]\"")
    if not a.place:
        ap.print_help()
        sys.exit(2)
    text, ok = answer(" ".join(a.place))
    print(text)
    sys.exit(0 if ok else 1)
