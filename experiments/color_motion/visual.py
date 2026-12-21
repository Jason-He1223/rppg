"""Frozen feature pooling for the visual and regional kernels."""

import numpy as np
from functools import lru_cache


def arr(path):
    x = np.load(path, allow_pickle=False).astype("float32", copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite array {path}")
    return x


def log(x):
    return np.log(np.maximum(x, 1e-6))


def l2(x):
    return np.sqrt(np.mean(x * x, axis=0) + 1.0e-9)


def transform(x):
    x = x.squeeze()
    assert x.ndim == 2 and x.shape[0] == 160, x.shape
    mu = x.mean(0)
    y = x - mu
    scale = x.std(1, keepdims=True).clip(1.0e-5)
    m = (x - x.mean(1, keepdims=True)) / scale
    mm = m.mean(0)
    v = m - mm
    d = np.diff(m, axis=0)
    dd = np.diff(d, axis=0)
    di = np.diff(dd, axis=0)
    # Channelwise texture, fluctuation speed, temporal curvature and occupancy.
    activity = l2(v)
    speed = l2(d)
    acc = l2(dd)
    motion = np.sqrt(np.mean(d * d, axis=1, keepdims=True) + 1.0e-8)
    z = v / (activity + 0.001)
    z = np.clip(z, -6, 6)
    persistence = np.concatenate([np.mean(z[:-lag] * z[lag:], 0) for lag in (1, 3, 9)])
    base1 = np.concatenate([mm, log(activity), log(speed)])
    curvature = np.concatenate([log(acc), log(l2(di)), log(l2(d / motion))])
    burst = np.concatenate(
        [log(speed / activity), log(acc / speed), log(np.mean(np.abs(d), 0) / speed)]
    )
    tail = np.concatenate([z.min(0), z.max(0), np.mean(z**3, 0), log(np.mean(z**4, 0))])
    bins = np.concatenate([np.abs(m).mean(0), np.mean(x <= 0, axis=0), x.min(0), x.max(0)])
    # Repeatability and variation of features across 8 contiguous subwindows.
    w = m.reshape(8, 20, -1)
    var = w.std(1)
    station = np.concatenate([log(w.mean(1).std(0)), log(var.mean(0)), log(var.std(0))])
    # Time-frequency statistics at relative rates; input samples need not share a physical FPS.
    freq = np.square(np.abs(np.fft.rfft(y, axis=0)))[1:]
    band = np.stack([freq[i:j].sum(0) for i, j in [(0, 5), (5, 20), (20, 50), (50, 80)]])
    rel = band / (band.sum(0) + 1e-7)
    power = log(band + 1e-6).ravel()
    ratio = log(rel + 1e-5).ravel()
    # Velocity covariance on a fixed signed projection. No fitted weights.
    proj = basis(x.shape[1])
    a = d @ proj
    a /= l2(a)
    yy = a.T @ a / len(a)
    cov = yy[np.triu_indices(len(yy), 1)]
    # Robust log residual amplitude after subtracting a five-sample local mean.
    ma = (m[:-4] + m[1:-3] + m[2:-2] + m[3:-1] + m[4:]) * 0.2
    resid = m[2:-2] - ma
    texture = np.concatenate(
        [log(np.abs(resid).mean(0)), log(l2(resid)), log(l2(np.diff(resid, axis=0)))]
    )
    return {
        k: v.astype("float32")
        for k, v in dict(
            norm=base1,
            curvature=curvature,
            burst=burst,
            tail=tail,
            occupancy=bins,
            station=station,
            spectrum=power,
            relative=ratio,
            persistence=persistence,
            vcov=cov,
            texture=texture,
        ).items()
    }


@lru_cache(None)
def basis(n):
    return np.random.default_rng(334).choice([-1, 1], size=(n, 48)).astype("float32") / np.sqrt(n)


def base_log(x):
    return np.log(np.maximum(x, 1.0e-7))


def encode_visual(x):
    if x.ndim == 3 and 1 in x.shape:
        x = x.squeeze()
    assert x.ndim == 2 and len(x) > 1, x.shape
    return [x.mean(0), base_log(x.std(0)), base_log(np.diff(x, axis=0).std(0))]


def extract(r):
    x = arr(r["latent_path"])
    w = arr(r["wave_path"]).reshape(-1)
    if x.shape != (64, 160, 8, 8) or w.shape != (160,):
        raise ValueError((x.shape, w.shape))
    # Pool region time series without discarding facial quadrants.
    z = x.reshape(64, 160, 2, 4, 2, 4).mean((3, 5)).reshape(64, 160, 4)
    a = z.mean(2)
    s = a.std(1)
    signal = (w - w.mean()) / (w.std() + 1e-6)
    ps = np.square(np.abs(np.fft.rfft(signal * np.hanning(160))))[1:]
    rel = ps / (ps.sum() + 1.0e-7)
    ac = np.correlate(signal, signal, "full")[160:200] / 160
    wave = np.r_[np.sqrt(rel), ac, rel.reshape(16, 5).sum(1)]
    proj = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-5)
    cor = (proj.transpose(0, 2, 1) @ proj) / 160
    ii, jj = np.triu_indices(4, 1)
    regional = np.r_[cor[:, ii, jj].ravel(), (proj * signal[None, :, None]).mean(1).ravel()]
    motion = np.r_[
        base_log(np.diff(a, axis=1).std(1)),
        base_log(np.diff(a, n=2, axis=1).std(1)),
        base_log(z.std(2).mean(1)),
        base_log(x.std((2, 3)).mean(1)),
    ]
    appearance = np.r_[a.mean(1), base_log(s), base_log(x.std((1, 2, 3)))]
    lip = encode_visual(arr(r["lip_path"]))
    vals = dict(
        wave=wave,
        region=regional,
        motion=motion,
        level=appearance,
        lip=lip[0],
        lip_time=np.r_[lip[1], lip[2]],
    )
    if r.get("dino_path"):
        dino = encode_visual(arr(r["dino_path"]))
        vals.update(dino=dino[0], dino_time=np.r_[dino[1], dino[2]])
    return {k: np.asarray(v, dtype="float32") for k, v in vals.items()}


def visual(row):
    o = {}
    for path, k in [("lip_path", "lip"), ("dino_path", "dino")]:
        if row.get(path):
            x = arr(row[path])
            o.update({k + "_" + n: v for n, v in transform(x).items()})
    return o


def extra(row):
    hi = arr(row["dino_path"])
    lo = arr(row["small_path"])
    f = arr(row["face_path"])
    assert hi.shape == lo.shape == f.shape == (160, 384)
    out = {}
    for key, x in [("face", f), ("resolution", hi - lo)]:
        v = encode_visual(x)
        out[key] = v[0].astype("float32")
        out[key + "_time"] = np.r_[v[1], v[2]].astype("float32")
        out.update({key + "_" + name: vec for name, vec in transform(x).items()})
    return out
