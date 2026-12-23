"""Open-Meteo client that stays inside the free tier (600/min, 5,000/hour, 10,000/day)."""
import sqlite3
import threading
import time

import requests

from .config import DATA

LIMITS = [(60, 540), (3600, 4600), (86400, 9300)]
BULK_MINUTE = 400  # training stops here each minute, leaving room for place lookups
_lock = threading.Lock()
_session = requests.Session()


class BudgetError(RuntimeError):
    pass


def _db():
    c = sqlite3.connect(DATA / "usage.db", timeout=30)
    c.execute("create table if not exists usage(t real, cost real)")
    return c


def used(window):
    c = _db()
    try:
        return c.execute("select coalesce(sum(cost),0) from usage where t>?",
                         (time.time() - window,)).fetchone()[0]
    finally:
        c.close()


def _record(cost):
    c = _db()
    with c:
        c.execute("delete from usage where t<?", (time.time() - 90000,))
        c.execute("insert into usage values(?,?)", (time.time(), cost))
    c.close()


def ready_at(cost):
    """Time when this many calls will fit the hourly and daily limits (now, if they already do)."""
    c = _db()
    rows = c.execute("select t, cost from usage order by t").fetchall()
    c.close()
    ready = now = time.time()
    for window, limit in LIMITS[1:]:
        live = [(t, x) for t, x in rows if t > now - window]
        excess = sum(x for _, x in live) + cost - limit
        for t, x in live:
            if excess <= 0:
                break
            excess -= x
            ready = max(ready, t + window)
    return ready


def require(cost):
    """Refuse a multi-request job up front rather than stopping halfway."""
    t = ready_at(cost)
    if t > time.time():
        raise BudgetError("The free weather-data allowance is used up for now. Try again after "
                          + time.strftime("%I:%M %p", time.localtime(t + 60)).lstrip("0") + ".")


def estimate(n_loc, n_days, n_series):
    return n_loc * max(1.0, max(1.0, n_days / 14) * n_series / 10)


def get(url, params, cost, wait=False):
    """GET with budgeting. wait=True sleeps for hourly/daily room; otherwise raises BudgetError."""
    for attempt in range(5):
        while True:
            with _lock:
                full = [(w, l) for w, l in LIMITS
                        if used(w) + cost > (BULK_MINUTE if w == 60 and wait else l)]
                if not full:
                    _record(cost)  # reserve before sending
                    break
            if not wait and any(w > 60 for w, _ in full):
                require(cost)
            time.sleep(2 if full[-1][0] == 60 else 60)
        try:
            r = _session.get(url, params=params, timeout=90)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            j = r.json()
            return j if isinstance(j, list) else [j]
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(15 * (attempt + 1))
            continue
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    raise RuntimeError("Weather service did not answer after 5 tries")
