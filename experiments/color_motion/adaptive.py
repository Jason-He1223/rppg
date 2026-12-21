"""Visual, regional rPPG, joint kernels and validation-fitted adaptive stacking."""

import numpy as np
import pandas as pd
from scipy.linalg import solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import softmax, expit
from sklearn.metrics import roc_auc_score as auc

VB = {
    "identity": ("", "time"),
    "normalized": ("norm", "occupancy", "station"),
    "motion": ("curvature", "texture", "spectrum"),
    "dynamics": ("burst", "relative", "persistence"),
    "shape": ("tail", "vcov"),
}
RB = {
    "baseline": ("wave", "region", "level", "motion"),
    "regional": ("local", "couple", "aligned", "cov"),
    "spatial": ("contrast", "dist", "sync"),
    "covariance": ("dcov", "scov", "acov"),
    "timing": ("band2", "mom", "aligned", "motion"),
    "context": ("level", "motion"),
}


def visual_keys(stream, block):
    return [stream + ("_" + s if s else "") for s in VB[block]]


def allkeys(streams):
    return set(
        [key for s in streams for b in VB for key in visual_keys(s, b)]
        + [k for v in RB.values() for k in v]
    )


def aggregate(arr, vid, chosen):
    if np.array_equal(vid, chosen):
        return arr.astype(np.float32, copy=False)
    out = np.zeros((len(chosen), arr.shape[1]), dtype=np.float64)
    pos = {v: i for i, v in enumerate(chosen)}
    ix = np.array([pos.get(v, -1) for v in vid], int)
    good = ix >= 0
    if good.sum() == len(chosen) and len(np.unique(ix[good])) == len(chosen):
        return arr[np.flatnonzero(good)[np.argsort(ix[good])]].astype(np.float32, copy=False)
    np.add.at(out, ix[good], arr[good])
    n = np.bincount(ix[good], minlength=len(chosen))
    assert (n > 0).all()
    return (out / n[:, None]).astype(np.float32)


def stats(x, tr, ids):
    s = {}
    for k, v in x.items():
        a = v[tr]
        mu = np.mean(a, axis=0, dtype=np.float64).astype(np.float32)
        sd = np.std(a, axis=0, dtype=np.float64).clip(1e-5).astype(np.float32)
        s[k + "_mu"] = mu
        s[k + "_sd"] = sd
        s[k + "_anchors"] = np.clip((v[ids] - mu) / sd, -5.0, 5.0)
    return s


def gram(a, b):
    k = a @ b.T / a.shape[1]
    return k


def make_kernels(x, s, streams):
    out = {}
    for side, specs in [("v", VB), ("r", RB)]:
        for name, blocks in specs.items():
            keys = (
                [v for stream in streams for v in visual_keys(stream, name)]
                if side == "v"
                else list(blocks)
            )
            linear = radial = None
            for key in keys:
                a = np.clip((x[key] - s[key + "_mu"]) / s[key + "_sd"], -5, 5).astype(
                    "float32", copy=False
                )
                b = s[key + "_anchors"]
                k = gram(a, b)
                dist = (a * a).mean(1)[:, None] + (b * b).mean(1)[None, :] - 2 * k
                np.maximum(dist, 0, out=dist)
                dist *= -0.5
                np.exp(dist, out=dist)
                if linear is None:
                    linear = k
                    radial = dist
                else:
                    linear += k
                    radial += dist
            linear /= len(keys)
            radial /= len(keys)
            out[side + "_" + name] = (linear, radial)
    return out


def basis_ids(y, tr):
    # Equal-count random anchors when the bank exceeds the exact solver budget.
    if len(tr) <= 1800:
        return tr
    rng = np.random.default_rng(42)
    n = min(384, min((y[tr] == i).sum() for i in (0, 1)))
    return np.concatenate([rng.choice(tr[y[tr] == i], n, replace=False) for i in (0, 1)])


def mix(mats, spec):
    parts = spec.split("+")
    h = 0.0
    for key in parts:
        name, mode = key.split(".")
        a, b = mats[name]
        h = h + (a if mode == "l" else b if mode == "g" else 0.5 * (a + b))
    return h / len(parts)


def configs():
    vs = []
    for t in ("l", "m", "g"):
        vs.extend(
            [
                "v_identity." + t,
                "+".join("v_" + k + "." + t for k in ["identity", "normalized", "motion"]),
            ]
        )
    vs += [
        "v_normalized.m",
        "v_motion.m",
        "v_dynamics.m",
        "v_shape.m",
        "v_identity.m+v_motion.m",
        "v_identity.m+v_normalized.m+v_motion.m+v_dynamics.m+v_shape.m",
    ]
    rs = [
        "r_baseline.m",
        "r_regional.m",
        "r_spatial.m",
        "r_covariance.m",
        "r_timing.m",
        "r_context.m",
        "r_baseline.m+r_timing.m",
        "r_regional.m+r_covariance.m+r_spatial.m",
        "r_context.l+r_spatial.l+r_timing.l",
        "r_baseline.m+r_regional.m+r_spatial.m+r_covariance.m+r_timing.m",
    ]
    specs = [("V", k, "", 0.0) for k in vs] + [("R", "", k, 0.0) for k in rs]
    for i, j in [
        (2, 0),
        (0, 5),
        (2, 1),
        (3, 9),
        (1, 8),
        (5, 9),
        (10, 6),
        (11, 7),
        (3, 1),
        (3, 0),
        (11, 9),
    ]:
        specs.append(("J", vs[i], rs[j], 0.25))
    return specs


def matrix(mats, spec):
    kind, v, r, w = spec
    if kind == "V":
        return mix(mats, v)
    if kind == "R":
        return mix(mats, r)
    a = mix(mats, v)
    b = mix(mats, r)
    return (a + w * b * (1 + a)) / (1 + 2 * w)


def fit_members(g, tr, y, exact):
    label = y[tr].astype(float)
    if exact:
        a = g[tr].astype("float64")
        center = None
        b = label - label.mean()
    else:
        z = g[tr].astype("float64")
        w = np.where(label == 1, 0.5 / label.mean(), 0.5 / (1.0 - label.mean()))
        center = np.average(z, axis=0, weights=w)
        z -= center
        t = z.T * w
        a = t @ z
        b = t @ (2 * label - 1.0)
    for reg in (0.03, 0.3, 3.0):
        coef = solve(a + reg * np.eye(a.shape[1]), b, assume_a="pos", check_finite=False)
        bias = 0.0 if center is None else -center @ coef
        pred = g @ coef + bias
        yield reg, coef, bias, pred


def soft_margin(g, ids, tr, y):
    # Explicit map into the RKHS spanned by the anchor videos.
    h = g[ids].astype("float64")
    l = cholesky((h + h.T) * 0.5 + 0.0001 * np.eye(len(h)), lower=True)
    q = solve_triangular(l, g[tr].astype(float).T, lower=True).T
    target = 2 * y[tr].astype(float) - 1.0
    w = np.where(target > 0, 0.5 / np.mean(target > 0), 0.5 / np.mean(target < 0))
    m = np.average(q, weights=w, axis=0)
    q = np.ascontiguousarray(q - m)

    def objective(params):
        theta = params[:-1]
        z = (q @ theta + params[-1]) * target
        f = np.dot(w, np.logaddexp(0.0, -z)) + 0.5 * lam * np.dot(theta, theta)
        deriv = -w * target * expit(-z)
        return f, np.r_[q.T @ deriv + lam * theta, deriv.sum()]

    p = np.zeros(len(h) + 1)
    for lam in (1.0, 0.05):
        result = minimize(
            objective, p, jac=True, method="L-BFGS-B", options=dict(maxiter=160, ftol=1.0e-8)
        )
        p = result.x
        if not np.isfinite(result.fun):
            raise ValueError(result)
        b = solve_triangular(l.T, p[:-1], lower=False)
        c = p[-1] - m @ p[:-1]
        yield lam, b, c, g @ b + c, result.nit, result.success


def pair_stats(y, z, group, reps=256):
    # Keep variant videos together when perturbing validation weights.
    idx, groups = pd.factorize(group)
    n = len(groups)
    a = idx[y == 1]
    b = idx[y == 0]
    rng = np.random.default_rng(1701)
    m = rng.exponential(1, (reps, n))
    m[0] = 1.0
    w = m[:, a].sum(1) * m[:, b].sum(1)
    pairs = (n * a[:, None] + b[None, :]).ravel()
    out = np.empty((len(m), z.shape[1]))
    for j, v in enumerate(z.T):
        diff = v[y == 1, None] - v[None, y == 0]
        p = np.bincount(
            pairs, weights=((diff > 0) + 0.5 * (diff == 0)).ravel(), minlength=n * n
        ).reshape(n, n)
        out[:, j] = ((m @ p) * m).sum(1) / w
    return out


def weights(a, mask):
    # Near-equivalent classifiers share mass. Use the same rule for all domains.
    x = a[:, mask]
    top = x[0].max()
    tau = np.clip((1 - top) * 0.12, 0.00015, 0.022)
    z = softmax((0.5 * x[:1] + 0.5 * x) / tau, axis=1)
    w = np.zeros(a.shape[1])
    w[mask] = 0.65 * z.mean(0) + 0.35 * z[0]
    return w


def transform(z, params):
    s = (z - params["mu"]) / params["sd"]
    heads = {k: s @ params[k] for k in ("vision", "rhythm", "interaction", "core")}
    base = heads["core"]
    r = heads["rhythm"]
    # Stronger correction for uncertain examples and a bounded influence per clip.
    heads["delta"] = np.tanh(r / 1.5) * 1.5
    heads["gate"] = 0.25 + 0.75 * expit((0.85 - np.abs(base)) / 0.28)
    return heads


def predict(z, params):
    p = transform(z, params)
    p["fixed"] = p["core"] + params["strength"] * p["delta"]
    p["fusion"] = p["core"] + params["strength"] * p["gate"] * p["delta"]
    return p


def learn(z, y, group, branch):
    mu = 0.5 * (z[y == 0].mean(0) + z[y == 1].mean(0))
    sd = np.sqrt(0.5 * (((z[y == 0] - mu) ** 2).mean(0) + ((z[y == 1] - mu) ** 2).mean(0))).clip(
        1.0e-6
    )
    a = pair_stats(y, z, group)
    w = dict(mu=mu, sd=sd)
    for k, b in [("vision", "V"), ("rhythm", "R"), ("interaction", "J"), ("core", "VJ")]:
        w[k] = weights(a, np.isin(branch, list(b)))
    p = transform(z, w)
    strengths = np.array([0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    choices = p["core"][:, None] + (p["gate"] * p["delta"])[:, None] * strengths
    good = pair_stats(y, choices, group)
    # Favor a small residual when the evidence for its extra weight is weak.
    utility = 0.5 * good.mean(0) + 0.5 * good[0] - 0.012 * strengths**2
    w["strength"] = np.array(strengths[np.argmax(utility)])
    w["curve"] = good[0]
    w["grid"] = strengths
    w["quality"] = a[0]
    return w


def ci(d, names):
    # The bootstrap unit is an entire source, keeping all its real/fake variants.
    ix, groups = pd.factorize(d.group)
    y = d.label.to_numpy()
    i = ix[y == 1]
    j = ix[y == 0]
    n = len(groups)
    w = np.random.default_rng(322).multinomial(n, np.ones(n) / n, size=5000).astype(float)
    scale = (w @ np.bincount(i, minlength=n)) * (w @ np.bincount(j, minlength=n))
    good = scale > 0.0
    idx = (n * i[:, None] + j[None, :]).ravel()
    result = {}
    for name in names:
        s = d[name].to_numpy()
        v = s[y == 1, None] - s[y == 0][None, :]
        mass = np.bincount(
            idx, weights=((v > 0) + 0.5 * (v == 0)).ravel(), minlength=n * n
        ).reshape(n, n)
        point = auc(y, s)
        assert abs(point - mass.sum() / len(idx)) < 1e-9
        result[name] = (point, ((w @ mass) * w).sum(1)[good] / scale[good])
    return result
