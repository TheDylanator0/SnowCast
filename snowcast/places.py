"""Turn what a person types ("denver co", "Oswego, NY", "13126") into places."""
import requests

STATES = dict(p.split(":") for p in (
    "AL:Alabama|AZ:Arizona|AR:Arkansas|CA:California|CO:Colorado|CT:Connecticut|DE:Delaware|DC:District of Columbia|"
    "FL:Florida|GA:Georgia|ID:Idaho|IL:Illinois|IN:Indiana|IA:Iowa|KS:Kansas|KY:Kentucky|LA:Louisiana|ME:Maine|"
    "MD:Maryland|MA:Massachusetts|MI:Michigan|MN:Minnesota|MS:Mississippi|MO:Missouri|MT:Montana|NE:Nebraska|"
    "NV:Nevada|NH:New Hampshire|NJ:New Jersey|NM:New Mexico|NY:New York|NC:North Carolina|ND:North Dakota|OH:Ohio|"
    "OK:Oklahoma|OR:Oregon|PA:Pennsylvania|RI:Rhode Island|SC:South Carolina|SD:South Dakota|TN:Tennessee|TX:Texas|"
    "UT:Utah|VT:Vermont|VA:Virginia|WA:Washington|WV:West Virginia|WI:Wisconsin|WY:Wyoming").split("|"))
STATES |= {"AK": "Alaska", "HI": "Hawaii"}  # recognized so we can say they are not covered
_FULL = {v.lower(): v for v in STATES.values()} | {k.lower(): v for k, v in STATES.items()}


class OutsideArea(ValueError):
    """The place exists but is not in the lower 48."""


def _covered(x):
    return 24 < x["latitude"] < 50 and x["longitude"] > -125


def is_bare_name(text):
    """A town with no state and no ZIP code, so it could be ambiguous."""
    r = readings(text)
    return len(r) == 1 and r[0][1] is None and not text.strip().isdigit()


def readings(text):
    """Possible (town, state) readings, most specific first."""
    text = " ".join(text.replace(",", " , ").split())
    if "," in text:
        town, state = (s.strip() for s in text.split(",", 1))
        state = state.replace(" ,", "").strip()
        return [(town, _FULL.get(state.lower(), state) or None)]
    words, out = text.split(), []
    for n in (3, 2, 1):  # "Washington" alone is a town; "charleston west virginia" ends in a state
        if len(words) > n and " ".join(words[-n:]).lower() in _FULL:
            out.append((" ".join(words[:-n]), _FULL[" ".join(words[-n:]).lower()]))
    return out + [(text, None)]


def search(text, limit=6):
    """Matching places in the lower 48, best first. May raise OutsideArea or requests.RequestException."""
    for town, state in readings(text):
        if len(town) < 2:
            continue
        r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params=dict(name=town, count=50, countryCode="US"), timeout=20)
        r.raise_for_status()
        hits = [x for x in r.json().get("results", []) if x.get("feature_code", "PPL").startswith("PPL")]
        if state:
            hits = [x for x in hits if x.get("admin1", "").lower() == state.lower()]
        # Exact names first, largest town first; then the service's own order.
        exact = [x for x in hits if x["name"].lower() == town.lower()]
        hits = sorted(exact, key=lambda x: -(x.get("population") or 0)) + [x for x in hits if x not in exact]
        if hits and not _covered(hits[0]):
            raise OutsideArea(f"{hits[0]['name']}, {hits[0].get('admin1', '')}")
        if hits:
            return [dict(name=f"{x['name']}, {x.get('admin1', '')}", lat=x["latitude"], lon=x["longitude"])
                    for x in hits if _covered(x)][:limit]
    return []
