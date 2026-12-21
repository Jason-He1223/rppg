"""Portable banks and a read-only importer for the original private project."""

from pathlib import Path
import os
import stat
import numpy as np
import pandas as pd
import adaptive
import heads
import ff_full

TAGS = ("ff", "fav", "clean", "cdf")
META = ["video_id", "split", "group", "label", "method"]
RUNS = dict(
    source="ablation_20261219_0844",
    regions="adaptive_fusion_20261219_0914",
    kernels="per_dataset_20261219_0939",
    focus="ff_focus_20261219_1014",
    color="color_transfer_20261219_1033",
)


def owned(root, relative):
    p = Path(root).absolute()
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(relative)
    for part in ("",) + rel.parts:
        p = p / part
        st = p.lstat()
        if stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid():
            raise ValueError(f"Expected owned input without symlinks: {p}")
    return p


def streams(t):
    return ["lip"] + (["dino", "face", "resolution"] if t == "ff" else [])


def check(x, keys, n):
    if set(x) != set(keys):
        raise ValueError(f"Missing or unexpected blocks {set(keys)^set(x)}")
    for k, a in x.items():
        if a.ndim != 2 or len(a) != n or not np.isfinite(a).all():
            raise ValueError(k)


def legacy(project, t, full=False, uniform=False):
    if uniform and t != "clean":
        raise ValueError("The uniform cache exists only for DF26")
    if full and t != "ff":
        raise ValueError("Full detector requires FF++")

    def load(run, name):
        return np.load(owned(project, Path(RUNS[run]) / name), allow_pickle=False)

    with load("regions", t + "_stack.npz") as z:
        d = pd.DataFrame({k: z[k] for k in META})
    ids = d.video_id.to_numpy()
    original = "df" if t == "clean" else t
    selected = adaptive.allkeys(streams(t))
    x = {}
    files = [
        ("source", original + ".npz"),
        ("regions", original + "_regions.npz"),
        ("kernels", t + "_visual.npz"),
        ("kernels", t + "_pulse.npz"),
    ]
    if t == "ff":
        files.append(("kernels", "ff_extra.npz"))
    ref = None
    for run, filename in files:
        with load(run, filename) as z:
            vids = z["video_id"]
            if ref is None:
                ref = vids
            elif not np.array_equal(vids, ref):
                raise ValueError("Window order mismatch " + filename)
            for k in sorted(selected.intersection(z.files)):
                if k in x:
                    raise ValueError("Duplicate block " + k)
                x[k] = adaptive.aggregate(z[k], vids, ids)
    check(x, selected, len(d))
    prefix = "df26_80/" if uniform else ""
    with load("color", prefix + t + "_inputs.npz") as z:
        if not np.array_equal(z["video_id"], ids):
            raise ValueError("Color order mismatch")
        cm = {k: z[k] for k in heads.KEYS}
    check(cm, heads.KEYS, len(d))
    extra = None
    if full:
        extra = {k: cm[k] for k in heads.C + heads.R}
        for filename in ["features.npz", "paired.npz", "pixel.npz"]:
            with load("focus", filename) as z:
                if not np.array_equal(z["video_id"], ids):
                    raise ValueError("Full bank order mismatch")
                for k in set(ff_full.keys).intersection(z.files):
                    if k not in extra:
                        extra[k] = z[k]
        check(extra, ff_full.keys, len(d))
    return d, x, cm, extra


def subset(bank, keep):
    d, *groups = bank
    return (
        d[keep].reset_index(drop=True),
        *[{k: v[keep] for k, v in x.items()} if x is not None else None for x in groups],
    )


def save(path, tag, d, x, cm, extra=None):
    state = {"tag": np.array(tag)}
    for k in d:
        state[k] = d[k].to_numpy(dtype=int if k == "label" else str)
    for prefix, bank in [("base_", x), ("cm_", cm), ("full_", extra or {})]:
        state.update({prefix + k: v for k, v in bank.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **state)


def read(path, tag, full=False):
    with np.load(path, allow_pickle=False) as f:
        if str(f["tag"]) != tag:
            raise ValueError("Bank and dataset tag disagree")
        d = pd.DataFrame({k: f[k] for k in META if k in f})

        def blocks(prefix, keys):
            b = {k: f[prefix + k] for k in keys}
            check(b, keys, len(d))
            return b

        return (
            d,
            blocks("base_", adaptive.allkeys(streams(tag))),
            blocks("cm_", heads.KEYS),
            blocks("full_", ff_full.keys) if full else None,
        )
