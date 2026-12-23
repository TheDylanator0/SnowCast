"""Honest scoring: learn from earlier storms only, test on later ones."""
import numpy as np

from .config import MODELS, THRESHOLDS
from .model import fit, predict


def brier(p, o):
    return float(np.mean((p - o) ** 2))


def subset(d, k):
    return {n: v[k] for n, v in d.items()}


def holdout(d, cut=20260201):
    return subset(d, d["date"] < cut), subset(d, d["date"] >= cut)


def report(d, cut=20260201, log=print):
    tr, te = holdout(d, cut)
    P = predict(fit(tr), te)
    keep = np.isfinite(P).all(1)
    te, P = subset(te, keep), P[keep]
    log(f"trained on {len(tr['y'])} rows, tested on {len(te['y'])} rows from {len(set(te['date']))} later days")
    votes = np.isfinite(te["x"]).sum(1)
    rows = []
    for j, t in enumerate(THRESHOLDS):
        o = (te["y"] >= t).astype(float)
        base = np.mean(tr["y"] >= t)
        ref = brier(np.full(len(o), base), o)
        vote = np.nansum(te["x"] >= t, axis=1) / votes
        # Best single model as a yes/no forecast, on the rows where it exists (day 1-5 models only).
        single = {}
        for k, m in enumerate(MODELS):
            f = np.isfinite(te["x"][:, k])
            if f.mean() > 0.9:
                single[m] = brier((te["x"][f, k] >= t).astype(float), o[f])
        best = min(single, key=single.get)
        rows.append(dict(inches=t, events=int(o.sum()), snowcast=brier(P[:, j], o), vote=brier(vote, o),
                         best=best, best_score=single[best], climatology=ref,
                         skill=1 - brier(P[:, j], o) / ref, vote_skill=1 - brier(vote, o) / ref))
        r = rows[-1]
        log(f">={t:>4} in  events {r['events']:>4}  Brier: snowcast {r['snowcast']:.4f} | model vote {r['vote']:.4f}"
            f" | best single {r['best_score']:.4f} ({best}) | climatology {ref:.4f}")
    log("reliability (forecast chance -> how often it happened)")
    for j, t in enumerate(THRESHOLDS[:4]):
        o, p = te["y"] >= t, P[:, j]
        bins = np.digitize(p, [0.05, 0.2, 0.4, 0.6, 0.8])
        log(f"  >={t} in: " + "  ".join(f"{p[bins == b].mean():.0%}->{o[bins == b].mean():.0%} (n={np.sum(bins == b)})"
                                        for b in range(6) if np.sum(bins == b) >= 15))
    for L in (1, 3, 5):
        q = te["lead"] == L
        log(f"  day {L}: " + "  ".join(
            f">={t}: snowcast {brier(P[q, j], te['y'][q] >= t):.4f} vs vote "
            f"{brier(np.nansum(te['x'][q] >= t, axis=1) / votes[q], te['y'][q] >= t):.4f}" for j, t in enumerate(THRESHOLDS[:4])))
    return rows
