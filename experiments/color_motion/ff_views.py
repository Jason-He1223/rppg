"""Optional aligned FF++ multi-view and temporal texture features."""

import numpy as np
from visual import arr, log, l2


def z(x):
    return (x - x.mean(0)) / (x.std(0) + 1.0e-5)


def scale(x):
    return x / (np.sqrt((x * x).mean(1, keepdims=True)) + 0.00001)


def pool(x):
    return np.r_[x.mean(0), log(x.std(0)), log(np.diff(x, axis=0).std(0))]


def gaps(x):
    d = np.diff(x, axis=0)
    return np.r_[
        log(np.abs(d).mean(0)), log(l2(np.diff(d, axis=0))), log(l2(d) / (x.std(0) + 1.0e-6))
    ]


def sim(x, y):
    return np.mean(z(x) * z(y), 0)


def local(x):
    v = x.reshape(8, 20, -1)
    means = v.mean(1)
    s = log(v.std(1))
    velocity = log(np.diff(v, axis=1).std(1))
    return np.r_[means.std(0), s.mean(0), s.std(0), velocity.mean(0), velocity.std(0)]


def inter(x, y):
    a = np.diff(x, axis=0)
    b = np.diff(y, axis=0)
    return np.r_[
        sim(x, y), sim(a, b), sim(a[1:], b[:-1]), sim(a[:-1], b[1:]), log(l2(a)) - log(l2(b))
    ]


def motion(x):
    v = np.diff(x, axis=0)
    energy = np.mean(v * v, axis=1)
    ix = np.argsort(energy)
    return np.r_[
        log(l2(v[ix[:54]])),
        log(l2(v[ix[-54:]])),
        np.mean(x[1:][ix[:54]], 0),
        np.mean(x[1:][ix[-54:]], 0),
    ]


def time_cov(x):
    a = z(x)
    return np.r_[[np.mean(a[t:] * a[:-t], 0) for t in [1, 2, 5, 10]]].reshape(-1)


def get(r):
    x = arr(r["lip_path"]).squeeze()
    hi, lo, face = [arr(r[k]) for k in ["dino_path", "small_path", "face_path"]]
    assert hi.shape == lo.shape == face.shape == (160, 384) and x.shape == (160, 512)
    # The two DINO views are aligned at each time index. Subtract common movements.
    h = scale(hi)
    f = scale(face)
    diff = h - f
    res = hi - lo
    vh = np.diff(h, axis=0)
    vf = np.diff(f, axis=0)
    # Remove the projection of lip velocity in the direction of face velocity.
    vv = vh - vf * ((vf * vh).sum(1, keepdims=True) / ((vf * vf).sum(1, keepdims=True) + 1.0e-6))
    ortho = np.r_[log(l2(vv)), log(l2(np.diff(vv, axis=0))), np.abs(vv).mean(0)]
    parts = dict(
        lip=pool(x),
        hi=pool(hi),
        face=pool(face),
        res=pool(res),
        diff=pool(diff),
        cross=inter(hi, face),
        resolution=inter(hi, lo),
        orthogonal=ortho,
        hl=local(h),
        fl=local(f),
        xl=local(x),
        dl=local(diff),
        rl=local(res),
        hm=motion(h),
        fm=motion(f),
        xm=motion(x),
        dm=motion(diff),
        rm=motion(res),
        hd=gaps(h),
        fd=gaps(f),
        xd=gaps(x),
        dd=gaps(diff),
        rd=gaps(res),
        ht=time_cov(h),
        ft=time_cov(f),
        xt=time_cov(x),
        dt=time_cov(diff),
    )
    return {k: w.astype("float32") for k, w in parts.items()}


def time_map(x):
    # Channel-agnostic frame distance and velocity, at 4-frame granularity.
    a = x.reshape(40, 4, -1)
    m = scale(a.mean(1))
    v = scale(np.diff(a, axis=1).std(1))
    i, j = np.triu_indices(40, 1)
    return np.r_[(m @ m.T)[i, j] / m.shape[1], (v @ v.T)[i, j] / v.shape[1]]


def spread(x):
    a = np.diff(x, axis=0)
    return np.r_[
        np.abs(a).mean(0),
        a.std(0),
        np.abs(np.diff(a, axis=0)).mean(0),
        np.abs(x - x.mean(0)).mean(0),
    ]


def change(x):
    a = np.diff(x, axis=0)
    return np.sqrt((a * a).mean(1))


def conditional(x, y):
    v = change(y)
    vx = np.diff(x, axis=0)
    o = np.argsort(v)
    lo = o[:53]
    hi = o[-53:]
    return np.r_[
        np.log(vx[lo].std(0) + 1.0e-6),
        np.log(vx[hi].std(0) + 1.0e-6),
        x[1:][hi].mean(0) - x[1:][lo].mean(0),
    ]


def describe(row):
    a, b, c, d = [
        arr(row[k]).squeeze() for k in ["lip_path", "resface_path", "dino_path", "face_path"]
    ]
    assert a.shape == b.shape == (160, 512)
    assert c.shape == d.shape == (160, 384)
    x, y = scale(a), scale(b)
    h, f = scale(c), scale(d)
    mask = x - y
    freq = {k: time_map(v) for k, v in zip(["x", "y", "h", "f"], [x, y, h, f])}
    rel = freq["x"] - freq["y"]
    rel2 = freq["h"] - freq["f"]
    corr = inter(x, y)
    resp = np.r_[spread(x), spread(y), spread(mask)]
    return {
        k: v.astype("float32")
        for k, v in dict(
            rface=pool(b),
            gap=pool(mask),
            sync=corr,
            disp=resp,
            lip_on_face=conditional(x, y),
            face_on_lip=conditional(y, x),
            dh_on_face=conditional(h, f),
            df_on_lip=conditional(f, h),
            pair_map=np.r_[rel, rel2],
            rstat=local(y),
            rcross=local(mask),
            rgrad=gaps(mask),
            rtime=time_cov(mask),
            activity=motion(y),
        ).items()
    }
