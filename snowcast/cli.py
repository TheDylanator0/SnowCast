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


def table(days):
    out = [f"{'':<10}{'Any':>6}{'1 in+':>8}{'3 in+':>8}{'6 in+':>8}{'12 in+':>8}"]
    return out + [f"{n:<10}{pct(r[0]):>6}" + "".join(f"{pct(v):>8}" for v in r[1:]) for n, r in days]


def ridge(lat, lon):
    """Lines with the odds and snowfall on nearby high ground, for mountain towns only."""
    from . import forecast
    try:
        g = forecast.high_ground(lat, lon)
        rows = forecast.odds(g["lat"], g["lon"]) if g else []
    except RuntimeError as e:  # includes BudgetError; the town's odds are still worth showing
        return ["", f"Odds for nearby high ground could not be loaded. {e}"]
    days = [(day_name(end), row) for end, row in rows if row[0] == row[0]]
    if not days:
        return []
    way = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
    where = (f"{round(g['feet'], -2):,.0f} ft, {g['miles']:.0f} mi {way[round(g['bearing'] / 45) % 8]}"
             f" (town: {round(g['town_feet'], -2):,.0f} ft)")
    if max(r[0] for _, r in days) < 0.1:
        return ["", f"Snow is also unlikely on nearby high ground: {where}."]
    return ["", f"Nearby high ground: {where}"] + table(days) + snowfall(g["lat"], g["lon"], rows)


def snowfall(lat, lon, rows):
    """Lines estimating the snowfall on each day that is likely enough to snow."""
    from . import forecast, wpc
    from .config import TOTAL_CHANCE, WPC_WEIGHT
    ends = [end for end, row in rows if row[0] >= TOTAL_CHANCE]
    if not ends:
        return []
    try:
        found = forecast.totals(lat, lon, ends)
    except RuntimeError as e:  # includes BudgetError; the odds are still worth showing
        return ["", f"Snowfall totals could not be loaded. {e}"]
    if not found:
        return ["", "No model has snowfall totals for this place right now."]

    official = forecast.official(lat, lon, tuple(end for end, _ in rows))
    center = {end: inches for end, (_, inches) in official.items() if end in found}
    best = {}
    for end, (k, t) in sorted(found.items()):
        best[end] = (k.mean() + t.mean()) / 2
        if end in center:
            best[end] += WPC_WEIGHT * (wpc.average(center[end]) - best[end])

    def line(name, estimate, kuchera, ten, k_range="", k_models="", t_range="", t_models=""):
        return (f"{name:<13}{estimate:>8.2f}{kuchera:>9.2f}{k_range:>13}{k_models:>8}"
                f"{ten:>7.2f}{t_range:>13}{t_models:>8}").rstrip()

    def spread(v):
        return f"{v.min():.2f}-{v.max():.2f}"

    out = ["", f"{'Snow (in)':<13}{'Estimate':>8}{'Kuchera':>9}{'Low-High':>13}{'Models':>8}"
               f"{'10:1':>7}{'Low-High':>13}{'Models':>8}"]
    out += [line(day_name(end), best[end], k.mean(), t.mean(), spread(k), len(k), spread(t), len(t))
            for end, (k, t) in sorted(found.items())]
    if len(found) > 1:  # no range: the lowest or highest model can differ from day to day
        out.append(line("Total", sum(best.values()), sum(k.mean() for k, _ in found.values()),
                        sum(t.mean() for _, t in found.values())))
    if center:
        out += ["", f"{'WPC (in)':<13}{'Average':>8}{'10th':>9}{'50th':>9}{'90th':>9}"]
        out += [f"{day_name(end):<13}{wpc.average(v):>8.2f}" + "".join(f"{x:>9.2f}" for x in v.values())
                for end, v in sorted(center.items())]
    return out


def answer(text):
    """Returns (message, ok)."""
    from . import forecast
    from .config import WPC_WEIGHT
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
    out = [h["name"], headline(days), ""] + table(days)
    out += snowfall(h["lat"], h["lon"], rows)
    out += ridge(h["lat"], h["lon"])
    if any("Kuchera" in line for line in out):
        out += ["", "Estimate is the average of the Kuchera and 10:1 figures.",
                "Low-High is the lowest and highest model."]
        if any("WPC" in line for line in out):
            out[-2] = (f"Estimate is {1 - WPC_WEIGHT:.0%} the average of Kuchera and 10:1, and {WPC_WEIGHT:.0%} WPC"
                       " where it has data.")
            out += ["WPC is the Weather Prediction Center. It gives a 10% chance of less than the",
                    "10th figure, and a 10% chance of more than the 90th."]
    if not forecast.official(h["lat"], h["lon"], tuple(end for end, _ in rows)):
        out += ["", "The Weather Prediction Center has no data right now, so this uses models alone."]
    if places.is_bare_name(text):
        town = h["name"].split(",")[0]
        others = [x["name"] for x in hits[1:] if x["name"].split(",")[0] == town][:3]
        if others:
            out += ["", "Not the one? Add the state. Also found: " + "; ".join(others)]
    return "\n".join(out), True


def list_models():
    """Returns (message, ok)."""
    from . import runs

    def clock(t):
        t = t.astimezone()
        return f"{t:%a} {t.month}/{t.day} {t:%I:%M %p}"

    def run_name(t):
        return f"{t:%a} {t.month}/{t.day} {t:%H}Z"

    live, saved = runs.live(), runs.saved()
    out = ["Newest run of each model (Z is UTC; Available is your local time)", "",
           f"{'Model':<14}{'Run':<16}Available"]
    out += [f"{name:<14}" + (f"{run_name(t[0]):<16}{clock(t[1])}" if t else "unknown") for name, t in live]
    ok = any(t for _, t in live)
    if not ok:
        out += ["", "Open-Meteo is not responding. Check your internet connection and try again."]
    out += ["", "These are downloaded fresh for every forecast, not saved.", ""]
    if saved:
        out += ["Saved on this computer", "", f"{'Model':<14}{'Run':<16}{'Maps':>4}{'Size':>10}"]
        out += [f"{'WPC':<14}{run_name(t):<16}{n:>4}{size / 1e6:>7.1f} MB" for t, n, size in saved]
        out += ["", "To delete the saved runs: snow clear"]
    else:
        out.append("No WPC runs are saved on this computer.")
    return "\n".join(out), ok


def clear():
    """Returns (message, ok)."""
    from . import runs
    count, freed, failed = runs.clear()
    if failed:
        return f"Cleared {count} saved WPC maps, but {failed} could not be deleted. Try again in a moment.", False
    if not count and not freed:
        return "No saved model runs to clear.", True
    return f"Cleared {count} saved WPC maps ({freed / 1e6:.1f} MB). The next forecast downloads what it needs.", True


COMMANDS = {"models": list_models, "clear": clear}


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
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="commands:\n  snow models   list the model runs in use now and those saved on this computer\n"
               "  snow clear    delete the saved model runs\n\n"
               "examples:  snow Denver CO   |   snow 13126   |   snow \"Coeur d'Alene, ID\"")
    ap.add_argument("place", nargs="*", help="town and state, town alone, or ZIP code (or a command, below)")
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
    text = " ".join(a.place)
    command = COMMANDS.get(text.lower())
    text, ok = command() if command else answer(text)
    print(text)
    sys.exit(0 if ok else 1)
