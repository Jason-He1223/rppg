"""Train, refit, score and evaluate one dataset at a time."""

import json
import numpy as np
import pandas as pd
import adaptive as ap
import heads
import ff_full


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def kernel_fit(x, streams, tr, y, model=None, out=None):
    """The two solvers share the same visual and physiological kernels."""
    ids = ap.basis_ids(y, tr)
    state = ap.stats(x, tr, ids)
    mats = ap.make_kernels(x, state, streams)
    groups = [[], []]
    checks = []
    for i, spec in enumerate(ap.configs()):
        g = ap.matrix(mats, spec)
        for _, coef, bias, pred in ap.fit_members(g, tr, y, len(ids) == len(tr)):
            groups[0].append((coef, bias, pred, spec[0]))
        for reg, coef, bias, pred, n, ok in ap.soft_margin(g, ids, tr, y):
            groups[1].append((coef, bias, pred, spec[0]))
            checks.append(dict(block=i, reg=reg, iterations=n, converged=bool(ok)))
    if out:
        pd.DataFrame(checks).to_csv(out, index=False)
    rows = groups[0] + groups[1]
    if model:
        np.savez(
            model,
            **state,
            coef=np.column_stack([r[0] for r in rows]),
            bias=np.array([r[1] for r in rows]),
            streams=np.asarray(streams),
        )
    return np.column_stack([r[2] for r in rows]), np.array([r[3] for r in rows])


def previous(x, model):
    state = read(model / "trained" / "kernel.npz")
    mats = ap.make_kernels(x, state, list(state["streams"]))
    out = [[], []]
    for i, spec in enumerate(ap.configs()):
        g = ap.matrix(mats, spec)
        for j, (start, width) in enumerate([(0, 3), (3 * len(ap.configs()), 2)]):
            sel = slice(start + i * width, start + (i + 1) * width)
            out[j].append(g @ state["coef"][:, sel] + state["bias"][sel])
    return ap.predict(np.column_stack(out[0] + out[1]), read(model / "trained" / "stack.npz"))


def validate(d, training=True):
    if d.video_id.duplicated().any() or d.video_id.isna().any():
        raise ValueError("One row required per unique video ID")
    if not training:
        return
    if set(d.split) != {"train", "val", "test"} or d.group.isna().any():
        raise ValueError("Expected group IDs and train, val and test splits")
    if d.groupby("group").split.nunique().max() != 1:
        raise ValueError("Source group overlaps splits")
    if d[d.split == "train"].group.nunique() < 5:
        raise ValueError("Five or more training groups required")
    for split, g in d.groupby("split"):
        if set(g.label) != {0, 1}:
            raise ValueError(f"{split} needs labels 0 and 1")


def train(tag, d, x, cm, full, out, gpu=False):
    """Only development data is accepted here. Hold the test rows outside this function."""
    if not set(d.split) == {"train", "val"}:
        raise ValueError("Expected development split")
    streams = ["lip"] + (["dino", "face", "resolution"] if tag == "ff" else [])
    (out / "trained").mkdir(parents=True, exist_ok=False)
    (out / "metrics").mkdir()
    tr, va = [np.flatnonzero(d.split == s) for s in ["train", "val"]]
    y = d.label.to_numpy(dtype=int)
    print("Fitting adaptive baseline", tag, flush=True)
    z, branch = kernel_fit(x, streams, tr, y, out=out / "metrics/development_convergence.csv")
    weights = ap.learn(z[va], y[va], d.group.to_numpy()[va], branch)
    np.savez(out / "trained/stack.npz", **weights)
    old = ap.predict(z[va], weights)
    signals = heads.train(tag, d, cm, old, out, gpu)
    if full is not None:
        if tag != "ff":
            raise ValueError("Supplementary model requires FF++")
        ff_full.train(d, full, out, signals)
    print("Refitting adaptive baseline on train + validation", flush=True)
    kernel_fit(
        x,
        streams,
        np.arange(len(d)),
        y,
        out / "trained/kernel.npz",
        out / "metrics/refit_convergence.csv",
    )
    (out / "model.json").write_text(
        json.dumps(dict(tag=tag, full=full is not None, streams=streams), indent=2) + "\n"
    )


def predict(d, x, cm, full, model):
    info = json.loads((model / "model.json").read_text())
    tag = info["tag"]
    old = previous(x, model)
    lock = json.loads((model / "metrics" / (tag + "_lock.json")).read_text())
    results = dict(
        vision=old["vision"],
        interaction=old["interaction"],
        base=old["fusion"],
        base_r=old["rhythm"],
    )
    for name in heads.SPECS:
        state = read(model / "trained" / (tag + "_" + name + ".npz"))
        results[name] = heads.forward(cm, state)
    results["fusion"] = heads.applied(results["base"], results, lock["fusion"])
    results["enhanced"] = heads.applied(results["base_r"], results, lock["enhanced"])
    if info["full"]:
        if full is None:
            raise ValueError("Missing FF++ full detector inputs")
        results["ff_full"] = heads.forward(full, read(model / "trained/ff_full.npz"))
        rule = json.loads((model / "metrics/ff_full_lock.json").read_text())
        results["ff_corrected"] = heads.applied(results["ff_full"], results, rule)
    p = pd.DataFrame(results)
    if not np.isfinite(p.to_numpy()).all():
        raise ValueError("Invalid scores")
    return pd.concat([d.reset_index(drop=True), p], axis=1)


def evaluate(p, dest):
    if set(p.split) != {"test"} or set(p.label) != {0, 1}:
        raise ValueError("Expected held-out videos")
    cols = [c for c in p if c not in ["video_id", "split", "group", "label", "method"]]
    metrics = ap.ci(p, cols)
    table = []
    for k, (v, reps) in metrics.items():
        ref = {
            "ff_corrected": "ff_full",
            "motion+latent": "base_r",
            "enhanced": "base_r",
            "joint": "lip",
        }.get(k, "base")
        a, b = metrics[ref]
        lo, hi = np.quantile((reps - b) * 100, [0.025, 0.975])
        table.append(
            dict(
                head=k,
                auc_pct=100 * v,
                reference=ref,
                delta_pp=100 * (v - a),
                low_pp=lo,
                high_pp=hi,
            )
        )
    df = pd.DataFrame(table)
    print(df.round(4).to_string(index=False))
    dest.mkdir(parents=True, exist_ok=True)
    p.to_csv(dest / "predictions.csv", index=False)
    df.to_csv(dest / "scores.csv", index=False)
    if "method" in p:
        by_method = []
        for method in sorted(p.loc[p.label == 1, "method"].unique()):
            a = p[(p.label == 0) | (p.method == method)]
            by_method.append(
                dict(method=method, n=len(a), **{k: 100 * ap.auc(a.label, a[k]) for k in cols})
            )
        pd.DataFrame(by_method).to_csv(dest / "methods.csv", index=False)
