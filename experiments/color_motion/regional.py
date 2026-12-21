"""Frozen RhythmFormer spatial readout and temporal covariance blocks."""

from pathlib import Path
import numpy as np
from visual import log as pulse_log

with np.load(Path(__file__).with_name("projection.npz"), allow_pickle=False) as state:
    W = state["weight"].reshape(64)
    B = state["bias"].item()
hann = np.hanning(160).astype(np.float32)
bands = [(1, 4), (4, 9), (9, 15), (15, 24), (24, 40), (40, 60), (60, 75), (75, 81)]


def local(x):
    # Apply the saved 1x1 readout at each 8x8 site before spatial averaging.
    y = (W @ x.reshape(64, -1)).reshape(160, 8, 8) + B
    glob = y.mean((1, 2))
    a = y.reshape(160, 4, 2, 4, 2).mean((2, 4)).reshape(160, 16)
    return glob, a


def log(x):
    return np.log(np.maximum(x, 1.0e-8))


def describe(x):
    g, r = local(x)
    u = np.column_stack((g, r))
    u -= u.mean(0)
    sd = u.std(0)
    z = u / (sd + 1e-6)
    C = z.T @ z / 160
    f = np.fft.rfft(z * hann[:, None], axis=0)
    power = abs(f) ** 2
    frac = np.stack([power[l:h].sum(0) for l, h in bands])
    frac = frac / (frac.sum(0) + 1e-9)
    band = np.log(frac + 1.0e-7)
    entr = -(frac * band).sum(0)
    # Compare local rhythm and propagation structure across four short segments.
    chunks = z.reshape(4, 40, 17)
    cn = chunks - chunks.mean(1, keepdims=True)
    cn /= cn.std(1, keepdims=True) + 1e-6
    cc = (cn[:, :, :1] * cn).mean(1)
    lag = np.stack([(z[:-t] * z[t:]).mean(0) for t in [1, 2, 3, 5, 8, 13, 21]])
    edge = C[1:, 1:][np.triu_indices(16, k=1)]
    coherence = np.stack(
        [
            np.real((f[l:h, :1].conj() * f[l:h]).sum(0))
            / np.sqrt((power[l:h, 0].sum() + 1.0e-7) * (power[l:h].sum(0) + 1.0e-7))
            for l, h in bands
        ]
    )
    d = np.diff(z, axis=0)
    jerk = np.diff(d, axis=0)
    motion = np.sqrt(np.mean(d * d, axis=1))
    aq = np.array(
        [
            log(sd[0]),
            np.median(log(sd[1:])),
            np.std(log(sd[1:])),
            np.mean(edge),
            np.std(edge),
            np.percentile(edge, 10),
            np.mean(C[0, 1:]),
            np.std(C[0, 1:]),
            np.mean(cc[:, 1:].std(0)),
            entr[0],
            np.mean(entr[1:]),
            np.std(entr[1:]),
            frac[:, 0].max(),
            frac[:, 1:].max(0).mean(),
            np.mean(coherence[:, 1:]),
            motion.mean(),
            motion.std(),
            np.max(motion),
            np.mean(jerk**2),
            np.max(abs(z[:, 0])),
        ]
    )
    compact = np.r_[
        band.ravel(), lag.ravel(), log(sd), entr, log(d.std(0)), log(jerk.std(0)), np.mean(z**4, 0)
    ]
    coupling = np.r_[edge, C[0, 1:], cc[:, 1:].mean(0), cc[:, 1:].std(0), coherence[:, 1:].ravel()]
    # Distinct auxiliary latent representation. Keep separate from projected signals.
    h = x.reshape(64, 160, 2, 4, 2, 4).mean((3, 5)).reshape(64, 160, 4)
    h -= h.mean(1, keepdims=True)
    coarse = h.mean(2)
    scale = coarse.std(1, keepdims=True) + 1.0e-6
    nh = coarse / scale
    channel_corr = (nh @ nh.T) / 160
    ii, jj = np.triu_indices(64, k=1)
    s = np.fft.rfft(nh * hann, axis=1)
    ps = np.square(np.abs(s))
    freq = log(np.stack([ps[:, l:q].sum(1) for l, q in bands]) / (ps[:, 1:].sum(1) + 1e-7))
    # Signed correlation of each latent channel with the local readout at matched sites.
    region4 = r.reshape(160, 2, 2, 2, 2).mean((2, 4)).reshape(160, 4)
    region4 /= region4.std(0) + 1.0e-6
    sig = (h / (h.std(1, keepdims=True) + 1.0e-6) * region4).mean(1)
    aligned = np.r_[
        sig.ravel(), (nh * z[:, 0]).mean(1), log(np.diff(nh, axis=1).std(1)), freq.ravel()
    ]
    return g, {
        k: v.astype("float32")
        for k, v in dict(
            quality=aq, local=compact, couple=coupling, aligned=aligned, cov=channel_corr[ii, jj]
        ).items()
    }


tri = np.triu_indices(64, k=1)


def corr(y):
    z = y - y.mean(1, keepdims=True)
    z = z / (np.sqrt((z * z).mean(1, keepdims=True)) + 0.00001)
    return ((z @ z.T) / z.shape[1])[tri]


def desc(x):
    assert x.shape == (64, 160, 8, 8)
    cell = x.reshape(64, 160, 4, 2, 4, 2).mean((3, 5)).reshape(64, 160, 16)
    y = cell.mean(2)
    dy = np.diff(y, axis=1)
    dy2 = np.diff(dy, axis=1)
    # Spatial contrast and temporal fluctuations on a 4x4 grid
    cm = cell.mean(1)
    sd = cell.std(1)
    mx = cell.std(2)
    contrast = np.r_[cm.ravel(), pulse_log(sd).ravel()]
    a = cell - y[:, :, None]
    a -= a.mean(1, keepdims=True)
    amp = np.sqrt(np.mean(a * a, 1))
    dist = np.r_[pulse_log(amp).ravel(), pulse_log(np.diff(a, axis=1).std(1)).ravel()]
    dcov = corr(dy)
    scov = corr(mx)
    acov = corr(dy2)
    # Invariant to overall temporal amplitude. Includes high-frequency energy.
    c = y - y.mean(1, keepdims=True)
    z = c / (c.std(1, keepdims=True) + 0.0001)
    power = np.abs(np.fft.rfft(c, axis=1)[:, 1:]) ** 2
    f = np.stack(
        [
            power[:, i:j].sum(1)
            for i, j in [(0, 3), (3, 6), (6, 12), (12, 20), (20, 32), (32, 48), (48, 64), (64, 80)]
        ]
    )
    band = np.r_[pulse_log(f).ravel(), pulse_log((f + 1.0e-7) / (f.sum(0) + 1.0e-7)).ravel()]
    lag = np.concatenate([(z[:, i:] * z[:, :-i]).mean(1) for i in [1, 2, 3, 5, 9, 16, 24, 32]])
    p = y.reshape(64, 8, 20)
    u = np.r_[
        pulse_log(p.std(2).mean(1)),
        pulse_log(p.std(2).std(1)),
        pulse_log(p.mean(2).std(1)),
        pulse_log(dy2.std(1)),
        pulse_log(np.abs(dy).mean(1)),
        (z**3).mean(1),
        pulse_log((z**4).mean(1)),
        z.max(1),
        z.min(1),
        lag,
    ]
    # Spatial coherence of latent fluctuations with the global trajectory.
    q = (cell - cm[:, None, :]) / (sd[:, None, :] + 0.00001)
    sync = np.r_[(q * z[:, :, None]).mean(1).ravel(), (q[:, 1:] * q[:, :-1]).mean(1).ravel()]
    return {
        k: v.astype(np.float32)
        for k, v in dict(
            contrast=contrast,
            dist=dist,
            dcov=dcov,
            scov=scov,
            acov=acov,
            band2=band,
            mom=u,
            sync=sync,
        ).items()
    }
