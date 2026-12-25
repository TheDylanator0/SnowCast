"""Bias correction, model weighting and calibrated snow probabilities.

1. For each model, lead time and weather setup, learn a multiplicative bias and an error size.
   Setups with few cases are pulled toward that model's overall record.
2. Combine the corrected models, trusting those with smaller errors more.
3. Turn the blend into a probability curve (a logistic distribution of sqrt(snow), censored
   below 0.1 inch), whose width depends on how much the models disagree.
"""
import json

import numpy as np

from .config import DATA, MEDIUM_RANGE, MODELS, PKG, REGIMES, THRESHOLDS, TRAIN_LEADS, TRUST
from .features import regime

PATH = DATA / "model.json"  # written by training; the bundled model is used until then
BUNDLED = PKG / "model.json"
K = 60.0  # pseudo-cases pulling a setup toward the model's overall record
MIN_CASES = 150  # a model needs this many cases at a lead before it is trusted
GROWTH = 1.64  # error variance per two more days of lead; from RRFS one and two days ahead, late 2026
TRACE = 0.316  # sqrt(0.1 inch)


def expit(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def split(a):
    d = dict(date=a[:, 0], lat=a[:, 1], lon=a[:, 2], elev=a[:, 3], lead=a[:, 4], temp=a[:, 5],
             qpf=a[:, 6], wind=a[:, 7], y=a[:, 8],
             x=np.maximum(a[:, 9:], 0))  # packing noise can leave tiny negatives; NaN stays NaN
    d["reg"] = regime(d["lat"], d["lon"], d["elev"], d["temp"], d["qpf"], d["wind"])
    return d


def fit_bias(d):
    """beta and error variance, shaped [lead, setup, model]; NaN where a model is unusable."""
    shape = (len(TRAIN_LEADS), len(REGIMES), len(MODELS))
    beta, var = np.full(shape, np.nan), np.full(shape, np.nan)
    x, y = np.sqrt(d["x"]), np.sqrt(d["y"])
    wet = (np.nanmax(np.nan_to_num(d["x"]), axis=1) >= 0.05) | (d["y"] >= 0.1)
    for i, lead in enumerate(TRAIN_LEADS):
        for k in range(len(MODELS)):
            ok = wet & (d["lead"] == lead) & np.isfinite(x[:, k])
            if ok.sum() < MIN_CASES:
                continue
            xx, yy, rr = x[ok, k], y[ok], d["reg"][ok]
            b0 = (xx @ yy) / max(xx @ xx, 1e-6)
            v0 = np.mean((yy - b0 * xx) ** 2)
            for r in range(len(REGIMES)):
                q = rr == r
                prior = K * np.mean(xx ** 2)
                b = (xx[q] @ yy[q] + prior * b0) / (xx[q] @ xx[q] + prior)
                beta[i, r, k] = b
                var[i, r, k] = (np.sum((yy[q] - b * xx[q]) ** 2) + K * v0) / (q.sum() + K)
    return beta, var


def at_lead(tab, lead, reg):
    """Interpolate a [lead, setup, model] table to each row's lead, tolerating NaN at one end."""
    L = np.array(TRAIN_LEADS, float)
    lead = np.clip(lead, L[0], L[-1])
    hi = np.clip(np.searchsorted(L, lead), 1, len(L) - 1)
    f = ((lead - L[hi - 1]) / (L[hi] - L[hi - 1]))[:, None]
    a, b = tab[hi - 1, reg], tab[hi, reg]
    out = a * (1 - f) + b * f
    out = np.where(f <= 1e-9, a, np.where(f >= 1 - 1e-9, b, out))
    return out


def extend(beta, var):
    """Let a model with no record at a longer lead keep its last one, with a larger error.

    Short-range models only have a record at one day, but often still cover part of the next day or two.
    """
    beta, var = beta.copy(), var.copy()
    for i in range(1, len(beta)):
        gap = np.isnan(var[i]) & np.isfinite(var[i - 1])
        beta[i][gap], var[i][gap] = beta[i - 1][gap], var[i - 1][gap] * GROWTH
    return beta, var


def trust(lead):
    """Weight multipliers [row, model] from the TRUST and MEDIUM_RANGE settings."""
    ramp = np.clip((np.asarray(lead, float) - 1) / 2, 0, 1)[:, None]
    boost = np.array([MEDIUM_RANGE.get(m, 1.0) for m in MODELS])
    return (1 + (boost - 1) * ramp) * [TRUST.get(m, 1.0) for m in MODELS]


def blend(d, beta, var):
    beta, var = extend(beta, var)
    b, v = at_lead(beta, d["lead"], d["reg"]), at_lead(var, d["lead"], d["reg"])
    z = np.sqrt(d["x"]) * b
    w = np.where(np.isfinite(z) & np.isfinite(v), 1 / v, 0.0) * trust(d["lead"])
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    z = np.nan_to_num(z)
    mu = (w * z).sum(1)
    sd = np.sqrt((w * (z - mu[:, None]) ** 2).sum(1))
    frac = (w * (z > TRACE)).sum(1)
    return mu, sd, frac, w


def design(d, mu, sd, frac):
    R = np.eye(len(REGIMES))[d["reg"]]
    lead = (d["lead"] - 3) / 2
    loc = np.column_stack([np.ones_like(mu), mu, frac, mu * lead, R[:, 1:]])
    warm = 1 / (1 + np.exp(-np.nan_to_num(d["temp"]))) - 0.5
    scale = np.column_stack([np.ones_like(mu), np.log(mu + 0.15), sd, lead, warm])
    return loc, scale


def fit_curve(d, beta, var):
    from scipy.optimize import minimize  # only training needs scipy

    mu, sd, frac, _ = blend(d, beta, var)
    A, B = design(d, mu, sd, frac)
    y, cens, na = np.sqrt(d["y"]), d["y"] < 0.1, A.shape[1]

    def nll(p):
        m, ls = A @ p[:na], np.clip(B @ p[na:], -4, 2)
        s = np.exp(ls)
        zc, z = (TRACE - m) / s, (y - m) / s
        F, G = expit(zc), expit(z)
        n = len(y)
        val = np.where(cens, np.logaddexp(0, -zc), np.logaddexp(0, -z) + np.logaddexp(0, z) + ls)
        dm = np.where(cens, (1 - F) / s, (1 - 2 * G) / s)
        dls = np.where(cens, (1 - F) * zc, (1 - 2 * G) * z + 1)
        g = np.concatenate([A.T @ dm, B.T @ dls]) / n
        reg = 1e-3 * np.r_[np.zeros(4), p[4:na], np.zeros(B.shape[1])]
        return val.mean() + 0.5 * p @ reg, g + reg

    p0 = np.r_[-0.3, 1.0, 0.3, np.zeros(na - 3), -1.2, 0.3, np.zeros(B.shape[1] - 2)]
    r = minimize(nll, p0, jac=True, method="L-BFGS-B", options=dict(maxiter=800))
    return r.x, na


def fit(d):
    beta, var = fit_bias(d)
    p, na = fit_curve(d, beta, var)
    return dict(beta=beta, var=var, p=p, na=na)


def predict(m, d, thresholds=THRESHOLDS):
    """Probability of at least each threshold: [row, threshold]."""
    mu, sd, frac, w = blend(d, m["beta"], m["var"])
    A, B = design(d, mu, sd, frac)
    loc, s = A @ m["p"][:m["na"]], np.exp(np.clip(B @ m["p"][m["na"]:], -4, 2))
    out = expit((loc[:, None] - np.sqrt(np.array(thresholds))) / s[:, None])
    out[w.sum(1) < 0.5] = np.nan
    return out


def save(m, info):
    PATH.write_text(json.dumps(dict(beta=m["beta"].tolist(), var=m["var"].tolist(),
                                    p=m["p"].tolist(), na=m["na"], models=MODELS, info=info)))


def load():
    j = json.loads((PATH if PATH.exists() else BUNDLED).read_text())
    if j["models"] != MODELS:
        raise RuntimeError("Saved model used a different model list; run: snow --train")
    return dict(beta=np.array(j["beta"], float), var=np.array(j["var"], float),
                p=np.array(j["p"]), na=j["na"], info=j["info"])
