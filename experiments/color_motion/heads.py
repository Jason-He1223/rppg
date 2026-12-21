"""Color, motion and RhythmFormer probes with group-disjoint development folds."""

import json
import numpy as np
import pandas as pd
from adaptive import pair_stats
import time
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score as auc
from scipy.special import softmax, expit
from scipy.linalg import solve


def scale(z, y):
    mu = 0.5 * (z[y == 0].mean(0) + z[y == 1].mean(0))
    sd = np.sqrt(0.5 * (((z[y == 0] - mu) ** 2).mean(0) + ((z[y == 1] - mu) ** 2).mean(0))).clip(
        1.0e-6
    )
    return mu, sd


blocks = {
    "M": "lip hi face res",
    "A": "lip hi face res rface",
    "V": "xl hl fl rl hm fm xm rm",
    "X": "diff cross resolution orthogonal gap sync disp",
    "P": "lip_on_face face_on_lip dh_on_face df_on_lip rstat rcross rgrad rtime activity",
    "D": "dct temporal_dct chroma_dct",
    "T": "spatial temporal",
    "C": "rgb pulse colorcorr pulsecorr luma motion",
    "R": "rf_aligned rf_cov rf_couple rf_local rf_dcov rf_acov rf_scov rf_band2 rf_mom rf_contrast rf_dist rf_sync",
}

C = blocks["C"].split()
R = blocks["R"].split()
V = "lip lip_time lip_norm lip_spectrum lip_texture lip_vcov".split()
BLOCKS = dict(Q=["pulse", "pulsecorr", "colorcorr"], C=C, R=R, L=["luma"], V=V)
SPECS = {
    "color": ["Q"],
    "motion": ["C"],
    "motion+latent": ["CCCR", "CCR", "CR"],
    "latent": ["R"],
    "luminance": ["L"],
    "lip": ["V"],
    "joint": ["VVC", "VC", "VVCR", "VCR"],
}
KEYS = sorted(set(C + R + V))

REGS = (0.03, 0.3, 3.0)


def fit(x, y, tr, te, keep=False, gpu=False):
    if gpu:
        import torch
    stats = {}
    grams = {}
    for k in KEYS:
        v = x[k]
        m = v[tr].mean(0, dtype=np.float64).astype("float32")
        sd = v[tr].std(0, dtype=np.float64).clip(1e-5).astype("float32")
        if keep:
            stats[k + "_m"] = m
            stats[k + "_s"] = sd
        u = np.clip((v - m) / sd, -5.0, 5.0).astype("float32")
        if gpu:
            a = torch.from_numpy(u).cuda()
            b = torch.from_numpy(u[tr]).cuda()
            h = (a @ b.T / u.shape[1]).double()
            del a, b
        else:
            h = (u @ u[tr].T / u.shape[1]).astype(float)
        for letter, items in BLOCKS.items():
            if k not in items:
                continue
            if letter not in grams:
                grams[letter] = h / len(items)
            else:
                grams[letter] += h / len(items)
        del h
    target = y[tr].astype(float)
    target -= target.mean()
    cols = []
    cfg = []
    if gpu:
        tgt = torch.from_numpy(target).cuda()[:, None]
        it = torch.as_tensor(tr, device="cuda")
        iv = torch.as_tensor(te, device="cuda")
    for group, specs in SPECS.items():
        for spec in specs:
            a = sum(grams[k] for k in spec) / len(spec)
            for reg in REGS:
                if gpu:
                    lhs = a.index_select(0, it)
                    lhs.diagonal().add_(reg)
                    L = torch.linalg.cholesky(lhs)
                    b = torch.cholesky_solve(tgt, L)
                    beta = b[:, 0].cpu().numpy()
                    raw = (a.index_select(0, iv) @ b)[:, 0].cpu().numpy()
                    del b, L, lhs
                else:
                    beta = solve(
                        a[tr] + reg * np.eye(len(tr)), target, assume_a="pos", check_finite=False
                    )
                    raw = a[te] @ beta
                cfg.append((group, spec, reg, beta))
                cols.append(raw)
            del a
    z = np.column_stack(cols)
    assert np.isfinite(z).all()
    return z, cfg, stats


def forward(x, state):
    y = state["bias"].item()
    for k in state["keys"]:
        y = y + np.clip((x[k] - state[k + "_m"]) / state[k + "_s"], -5, 5) @ state[k + "_w"]
    return y


def correction(signal, base, kind):
    if kind == "fixed":
        return signal
    gate = 0.25 + 0.75 * expit((0.85 - np.abs(base)) / 0.28)
    return gate * 1.5 * np.tanh(signal / 1.5)


def tune(y, groups, base, signals):
    # Tie-break in favor of no change. A stronger residual must win after group perturbation.
    cols = [base]
    choices = [dict(head="none", kind="fixed", alpha=0.0)]
    for name, r in signals.items():
        for kind in ("gated", "fixed"):
            for alpha in (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0):
                cols.append(base + alpha * correction(r, base, kind))
                choices.append(dict(head=name, kind=kind, alpha=alpha))
    v = pair_stats(y, np.column_stack(cols), groups)
    for i, c in enumerate(choices):
        c["validation_auc"] = float(v[0, i])
        c["utility"] = float(0.5 * v[0, i] + 0.5 * v[:, i].mean() - 0.002 * c["alpha"] ** 2)
    return max(choices, key=lambda a: a["utility"]), choices


def applied(base, signals, rule):
    if rule["head"] == "none":
        return base
    return base + rule["alpha"] * correction(signals[rule["head"]], base, rule["kind"])


def train(t, d, x, old, output, gpu=False):
    start = time.monotonic()
    y = d.label.to_numpy().astype(int)
    g = d.group.to_numpy()
    tr, va = [np.flatnonzero(d.split == sp) for sp in ["train", "val"]]
    assert not set(g[tr]) & set(g[va]) and len(y) == len(tr) + len(va)
    print(t, "development", len(tr), len(va), "GPU", gpu, flush=True)
    z = np.full((len(d), len(REGS) * sum(map(len, SPECS.values()))), np.nan)
    for n, (u, v) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=214).split(tr, y[tr], g[tr])
    ):
        assert not set(g[tr[u]]) & set(g[tr[v]])
        z[tr[v]], _, _ = fit(x, y, tr[u], tr[v], gpu=gpu)
        print(t, n, round(time.monotonic() - start, 2), flush=True)
    z[va], spec, _ = fit(x, y, tr, va, gpu=gpu)
    assert np.isfinite(z).all()
    df = pd.DataFrame(
        [
            dict(head=h, spec=s, reg=l, oof_auc=auc(y[tr], a[tr]), val_auc=auc(y[va], a[va]))
            for a, (h, s, l, _) in zip(z.T, spec)
        ]
    )
    merit = 0.55 * df.oof_auc.to_numpy() + 0.45 * df.val_auc.to_numpy()
    mu, sd = scale(z[va], y[va])
    weights = {}
    out = {}
    for name in SPECS:
        ok = (df["head"] == name).values
        w = np.zeros(len(df))
        w[ok] = softmax(merit[ok] / 0.009) / sd[ok]
        weights[name] = w
        out[name] = (z[va] - mu) @ w
        df["weight_" + name] = w * sd
    # All data-dependent choices stop here, before the train+validation refit.
    chosen, grid = tune(
        y[va], g[va], old["fusion"], {k: out[k] for k in ["motion+latent", "motion", "joint"]}
    )
    chosen_r, grid_r = tune(
        y[va], g[va], old["rhythm"], {k: out[k] for k in ["motion+latent", "motion", "color"]}
    )
    lock = dict(
        tag=t,
        n_train=len(tr),
        n_val=len(va),
        method="same grouped ridge, per-dataset weights",
        validation={k: auc(y[va], v) for k, v in out.items()},
        previous=auc(y[va], old["fusion"]),
        previous_r=auc(y[va], old["rhythm"]),
        fusion=chosen,
        enhanced=chosen_r,
    )
    print(json.dumps(lock), flush=True)
    df.to_csv(output / "metrics" / (t + "_fit.csv"), index=False)
    pd.DataFrame(grid).to_csv(output / "metrics" / (t + "_fusion_grid.csv"), index=False)
    pd.DataFrame(grid_r).to_csv(output / "metrics" / (t + "_rhythm_grid.csv"), index=False)
    with (output / "metrics" / (t + "_lock.json")).open("w") as f:
        json.dump(lock, f, indent=2)
    ids = np.arange(len(y))
    raw, cfg, stats = fit(x, y, ids, ids, keep=True, gpu=gpu)
    assert [a[:3] for a in cfg] == [a[:3] for a in spec]
    for name, w in weights.items():
        active = sorted(set(k for spec in SPECS[name] for letter in spec for k in BLOCKS[letter]))
        state = {"bias": -mu @ w, "keys": np.asarray(active)}
        for k in active:
            coef = np.zeros(len(y))
            for weight, (h, s, r, beta) in zip(w, cfg):
                if not weight:
                    continue
                for letter in s:
                    if k in BLOCKS[letter]:
                        coef += weight * beta / (len(s) * len(BLOCKS[letter]))
            state[k + "_m"] = stats[k + "_m"]
            state[k + "_s"] = stats[k + "_s"]
            u = np.clip((x[k] - stats[k + "_m"]) / stats[k + "_s"], -5, 5)
            state[k + "_w"] = u.T @ coef / u.shape[1]
        delta = np.max(abs(forward(x, state) - (raw - mu) @ w))
        print("collapsed linear replay", name, delta, flush=True)
        assert delta < 0.002
        with (output / "trained" / (t + "_" + name + ".npz")).open("wb") as f:
            np.savez(f, **state)
    print("fit complete", t, round(time.monotonic() - start, 1), flush=True)
    return out
