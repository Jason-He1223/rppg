"""Build one row per video from a CSV of aligned windows and run frame-order ablations."""

import csv
from collections import OrderedDict
import numpy as np
import pandas as pd
import adaptive
import banks
import engine
import ff_full
import ff_views
import heads
import regional
import rgb
import visual
from crop import get_lip_window


def groups(path):
    videos = OrderedDict()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("video_id"):
                raise ValueError("Expected video_id")
            for k, v in list(r.items()):
                if k.endswith("_path") and v:
                    r[k] = path.parent / v
            videos.setdefault(r["video_id"], []).append(r)
    if not videos:
        raise ValueError("Empty input CSV")
    for v, rows in videos.items():
        meta = {k: rows[0][k] for k in banks.META if k in rows[0] and rows[0][k] != ""}
        if any(any(row.get(k) != a for k, a in meta.items()) for row in rows):
            raise ValueError(f"Inconsistent metadata for {v}")
        if "label" in meta:
            meta["label"] = int(meta["label"])
        if "split" in meta and not {"group", "label"} <= meta.keys():
            raise ValueError("Labeled windows require label and group")
        if len({row["crop_path"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate window for {v}")
        yield meta, rows


def crops(row):
    a = np.load(row["crop_path"], allow_pickle=False)
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1:] != (96, 96, 3) or not 60 <= len(a) <= 160:
        raise ValueError("Expected 60 to 160 uint8 RGB lip frames at 96x96")
    return a


def window(row, tag, full, uniform):
    latent = visual.arr(row["latent_path"])
    waveform = visual.arr(row["wave_path"]).reshape(160)
    if latent.shape != (64, 160, 8, 8) or visual.arr(row["lip_path"]).squeeze().shape != (160, 512):
        raise ValueError("Check latent and lip dimensions")
    g, region = regional.describe(latent)
    if not np.allclose(g, waveform, atol=1.0e-4, rtol=1.0e-4):
        raise ValueError("The projected RhythmFormer signal disagrees with the waveform")
    x = visual.extract(row)
    x.update(region)
    x.update(regional.desc(latent))
    x.update(visual.visual(row))
    if tag == "ff":
        x.update(visual.extra(row))
    native = crops(row)
    if (
        uniform
        and "native_frames" in row
        and int(row["native_frames"]) < 160
        and len(native) != int(row["native_frames"])
    ):
        raise ValueError("Uniform control requires the original native crops before interpolation")
    arr = get_lip_window(native, 0).astype("float32")
    if uniform:
        color = rgb.describe_grid(rgb.uniform_window(native, 0))
    else:
        grid = arr.reshape(160, 8, 12, 8, 12, 3).mean((2, 4)).reshape(160, 64, 3)
        color = rgb.describe_grid(grid)
    cm = {**color, **{k: x[k] for k in heads.V}, **{k: x[k[3:]] for k in heads.R}}
    result = [{k: x[k] for k in adaptive.allkeys(banks.streams(tag))}, cm]
    if full:
        a = ff_views.get(row)
        a.update(ff_views.describe(row))
        a.update(rgb.describe(arr))
        a.update({k: cm[k] for k in heads.R})
        result.append({k: a[k] for k in ff_full.keys})
    return result


def average(items):
    return {
        k: np.mean([a[k] for a in items], axis=0, dtype=np.float64).astype("float32")
        for k in items[0]
    }


def prepare(path, tag, out, full=False, uniform=False):
    rows = list(groups(path))
    d = pd.DataFrame([meta for meta, _ in rows])
    engine.validate(d, training="split" in d)
    arrays = []
    for i, (meta, items) in enumerate(rows):
        data = [window(r, tag, full, uniform) for r in items]
        if not i:
            arrays = [
                {k: np.empty((len(rows), len(v)), np.float32) for k, v in store.items()}
                for store in data[0]
            ]
        for target, values in zip(arrays, zip(*data)):
            for k, v in average(values).items():
                if not np.isfinite(v).all():
                    raise ValueError((meta["video_id"], k))
                target[k][i] = v
        if i % 100 == 0:
            print("Processed", i + 1, "of", len(rows), flush=True)
    banks.save(out, tag, d, *arrays)


def order(path, tag, model, out):
    import json

    if json.loads((model / "model.json").read_text())["tag"] != tag:
        raise ValueError("Model mismatch")
    rows = {a["video_id"]: b for a, b in groups(path) if a.get("split") == "test"}
    d = pd.DataFrame([a for a, b in groups(path) if a.get("split") == "test"])
    if d.empty:
        raise ValueError("A labeled test split is required")
    if tag == "cdf":
        f = d[d.label == 1].groupby("group", group_keys=False).sample(n=12, random_state=214)
        d = pd.concat([d[d.label == 0], f], ignore_index=True)
    models = {
        k: engine.read(model / "trained" / (tag + "_" + k + ".npz")) for k in ["motion", "color"]
    }
    pred = []
    for v in d.video_id:
        variants = [rgb.transform(get_lip_window(crops(r), 0)) for r in rows[v]]
        scores = {}
        for variant in variants[0]:
            x = average([r[variant] for r in variants])
            for name, state in models.items():
                scores[name + "_" + variant] = float(heads.forward(x, state))
        pred.append(scores)
    out.mkdir(parents=True, exist_ok=False)
    pd.concat([d.reset_index(drop=True), pd.DataFrame(pred)], axis=1).to_csv(
        out / "order_predictions.csv", index=False
    )
    table = pd.DataFrame(
        [
            dict(head=k, auc_pct=100 * adaptive.auc(d.label, x))
            for k, x in pd.DataFrame(pred).items()
        ]
    )
    table.to_csv(out / "order.csv", index=False)
    print(table.to_string(index=False))
