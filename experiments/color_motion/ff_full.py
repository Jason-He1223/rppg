"""Additional FF++ full detector. Independent of the primary adaptive model."""

import numpy as np
from scipy.linalg import solve
from heads import blocks

groups = {k: v.split() for k, v in blocks.items()}
keys = sorted(set(sum(groups.values(), [])))
specs = {
    "visual": ["M", "A", "MV", "AV", "MAX", "AVXP", "AAVX", "MAV"],
    "pixel": ["D", "T", "C", "DT", "DTC", "DTCR"],
    "joint": [
        "MAD",
        "MMDT",
        "MMAC",
        "AAVDT",
        "MAVDTC",
        "AAXDT",
        "MAVXPDTC",
        "MAVR",
        "MMAAVDTR",
        "MAVXPDTCR",
        "MMAVXPDTC",
        "MAVXRR",
    ],
}
regs = [0.03, 0.3, 3.0]


def gram(x, idx, keep=False):
    state = {}
    km = {}
    for k in keys:
        v = x[k]
        mu = v[idx].mean(0, dtype=np.float64).astype("float32")
        sd = v[idx].std(0, dtype=np.float64).clip(1e-5).astype("float32")
        u = np.clip((v - mu) / sd, -5.0, 5.0).astype("float32")
        km[k] = (u @ u[idx].T / u.shape[1]).astype(float)
        if keep:
            state[k + "_m"] = mu
            state[k + "_s"] = sd
    return {k: sum(km[j] for j in items) / len(items) for k, items in groups.items()}, state


def regress(x, tr, te, keep=False):
    g, s = gram(x, tr, keep)
    t = x["label"][tr].astype(float)
    t -= t.mean()
    pred = []
    coef = []
    for group, names in specs.items():
        for name in names:
            k = sum(g[c] for c in name) / len(name)
            for reg in regs:
                beta = solve(k[tr] + reg * np.eye(len(tr)), t, assume_a="pos", check_finite=False)
                pred.append(k[te] @ beta)
                coef.append((group, name, reg, beta))
    return np.column_stack(pred), coef, s


def train(d, x, out, signals):
    """Fit the original full feature family and the separate validation-selected residual."""
    import json
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score as auc
    from scipy.special import softmax
    from heads import scale, tune, forward

    y = d.label.to_numpy(dtype=int)
    g = d.group.to_numpy()
    tr, va = [np.flatnonzero(d.split == s) for s in ("train", "val")]
    x = dict(x, label=y)
    z = np.zeros((len(d), len(regs) * sum(map(len, specs.values()))))
    for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=214).split(tr, y[tr], g[tr]):
        if set(g[tr[i]]) & set(g[tr[j]]):
            raise ValueError("Overlapping groups")
        z[tr[j]], _, _ = regress(x, tr[i], tr[j])
    z[va], cfg, _ = regress(x, tr, va)
    merit = np.array([0.55 * auc(y[tr], p[tr]) + 0.45 * auc(y[va], p[va]) for p in z.T])
    mu, sd = scale(z[va], y[va])
    w = softmax(merit / 0.009) / sd
    v = (z[va] - mu) @ w
    rule, grid = tune(
        y[va], g[va], v, {n: signals[n] for n in ["motion+latent", "motion", "joint"]}
    )
    pd.DataFrame(grid).to_csv(out / "metrics/ff_full_grid.csv", index=False)
    (out / "metrics/ff_full_lock.json").write_text(json.dumps(rule, indent=2))
    ids = np.arange(len(d))
    raw, params, state = regress(x, ids, ids, True)
    state.update(keys=np.asarray(keys), bias=-mu @ w)
    for k in keys:
        b = np.zeros(len(d))
        for wt, (_, s, _, coef) in zip(w, params):
            for letter in s:
                if k in groups[letter]:
                    b += wt * coef / (len(s) * len(groups[letter]))
        u = np.clip((x[k] - state[k + "_m"]) / state[k + "_s"], -5.0, 5.0)
        state[k + "_w"] = u.T @ b / u.shape[1]
    if np.max(np.abs(forward(x, state) - (raw - mu) @ w)) >= 0.002:
        raise ValueError("Full model replay mismatch")
    np.savez(out / "trained/ff_full.npz", **state)
