"""Temporal descriptors from 160 RGB lip crops and matched perturbation controls."""

import numpy as np
from scipy.fft import dctn
from scipy.signal import resample


def log(x):
    return np.log(np.maximum(x, 1.0e-8))


def norm(y):
    a = y - y.mean(0)
    return a / (a.std(0) + 1.0e-7)


def spectral(a):
    a = norm(a)
    ff = np.fft.rfft(a * np.hanning(len(a))[:, None], axis=0)
    power = abs(ff) ** 2
    bins = [(1, 4), (4, 8), (8, 14), (14, 22), (22, 35), (35, 55), (55, 80)]
    bands = np.stack([power[i:j].sum(0) for i, j in bins])
    bands = log(bands / (bands.sum(0) + 1.0e-8) + 1.0e-7)
    lag = np.stack([(a[i:] * a[:-i]).mean(0) for i in [1, 2, 4, 8, 16, 24]])
    return np.r_[bands.ravel(), lag.ravel()]


def coherence(x):
    z = norm(x)
    g = z.mean(1)
    g = norm(g)
    edge = (z.T @ z) / len(z)
    return np.r_[edge[np.triu_indices(z.shape[1], 1)], (z * g[:, None]).mean(0), log(np.std(x, 0))]


def blocks(img):
    # 36 time samples in different locations, 8x8 frequency filters per tile.
    u = img.reshape(len(img), 12, 8, 12, 8).transpose(0, 1, 3, 2, 4)
    a = np.abs(dctn(u, axes=(-2, -1), norm="ortho", workers=1)).reshape(len(img), 12, 12, 64)[
        :, :, :, 1:
    ]
    energy = a.mean((1, 2))
    region = a.reshape(len(img), 3, 4, 3, 4, 63).mean((2, 4))
    return np.r_[
        log(energy.mean(0)),
        log(energy.std(0)),
        log(region.mean(0)).ravel(),
        log(region.std(0)).ravel(),
    ]


def texture(g):
    dx = g[:, :, 1:] - g[:, :, :-1]
    dy = g[:, 1:, :] - g[:, :-1, :]
    xx = dx[:, :, 1:] - dx[:, :, :-1]
    yy = dy[:, 1:, :] - dy[:, :-1, :]
    xy = dx[:, 1:, :] - dx[:, :-1, :]
    p = []
    for w in (dx, dy, xx, yy, xy):
        w = w[:, :90, :90].reshape(len(g), 6, 15, 6, 15)
        a = np.abs(w).mean((2, 4))
        b = np.sqrt((w * w).mean((2, 4)))
        p += [
            log(a.mean(0)).ravel(),
            log(a.std(0)).ravel(),
            log(b.mean(0)).ravel(),
            (a / (b + 1.0e-6)).mean(0).ravel(),
        ]
    return np.concatenate(p)


def describe(c):
    assert c.shape == (160, 96, 96, 3)
    grid = c.reshape(160, 8, 12, 8, 12, 3).mean((2, 4)).reshape(160, 64, 3)
    # Normalized temporal difference, explicit red-green and blue-green contrasts.
    delta = (grid[1:] - grid[:-1]) / (grid[1:] + grid[:-1] + 1.0)
    u = delta[:, :, 1] - delta[:, :, 0]
    v = delta[:, :, 1] - delta[:, :, 2]
    y = delta.mean(2)
    pulse = u + v * (u.std(0) / (v.std(0) + 1e-6))
    freq = np.r_[spectral(u), spectral(v), spectral(y)]
    chrom = grid / (grid.mean(0, keepdims=True) + 1.0)
    s = chrom[:, :, 1] - 0.5 * (chrom[:, :, 0] + chrom[:, :, 2])
    r = np.r_[spectral(pulse), spectral(s)]
    corr = coherence(s)
    dcorr = coherence(pulse)
    lum = coherence(y)
    motion = np.r_[
        log(delta.std(0)).ravel(),
        log(np.diff(delta, axis=0).std(0)).ravel(),
        (norm(u) * norm(v)).mean(0),
        (norm(y) * norm(pulse)).mean(0),
    ]
    pick = np.linspace(1, 158, 36).round().astype(int)
    y = c[pick].mean(3)
    prev = c[pick - 1].mean(3)
    nxt = c[pick + 1].mean(3)
    dd = y - 0.5 * (prev + nxt)
    cr = c[pick, :, :, 0] - c[pick, :, :, 1]
    cb = c[pick, :, :, 2] - c[pick, :, :, 1]
    out = dict(
        rgb=freq,
        pulse=r,
        colorcorr=corr,
        pulsecorr=dcorr,
        luma=lum,
        motion=motion,
        dct=blocks(y),
        temporal_dct=blocks(dd),
        chroma_dct=np.r_[blocks(cr), blocks(cb)],
        spatial=texture(y),
        temporal=texture(dd),
    )
    return {k: v.astype(np.float32) for k, v in out.items()}


def describe_grid(grid):
    # Normalized temporal difference, explicit red-green and blue-green contrasts.
    delta = (grid[1:] - grid[:-1]) / (grid[1:] + grid[:-1] + 1.0)
    u = delta[:, :, 1] - delta[:, :, 0]
    v = delta[:, :, 1] - delta[:, :, 2]
    y = delta.mean(2)
    pulse = u + v * (u.std(0) / (v.std(0) + 1e-6))
    freq = np.r_[spectral(u), spectral(v), spectral(y)]
    chrom = grid / (grid.mean(0, keepdims=True) + 1.0)
    s = chrom[:, :, 1] - 0.5 * (chrom[:, :, 0] + chrom[:, :, 2])
    r = np.r_[spectral(pulse), spectral(s)]
    corr = coherence(s)
    dcorr = coherence(pulse)
    lum = coherence(y)
    motion = np.r_[
        log(delta.std(0)).ravel(),
        log(np.diff(delta, axis=0).std(0)).ravel(),
        (norm(u) * norm(v)).mean(0),
        (norm(y) * norm(pulse)).mean(0),
    ]
    out = dict(rgb=freq, pulse=r, colorcorr=corr, pulsecorr=dcorr, luma=lum, motion=motion)
    return {k: v.astype(np.float32) for k, v in out.items()}


def transform(c):
    grid = c.astype("float32").reshape(160, 8, 12, 8, 12, 3).mean((2, 4)).reshape(160, 64, 3)
    # Identical permutations for every sample and spatial cell. Keep pixel values exactly.
    perm = np.random.default_rng(311).permutation(160)
    blocks = np.random.default_rng(311).permutation(np.arange(160).reshape(8, 20)).reshape(-1)
    return {
        k: describe_grid(grid[ix])
        for k, ix in [
            ("native", np.arange(160)),
            ("block_shuffle", blocks),
            ("frame_shuffle", perm),
            ("reverse", np.arange(159, -1, -1)),
        ]
    }


def uniform_window(frames, start):
    video = frames[start : start + 160]
    n = len(video)
    if n < 80:
        raise ValueError("fewer than 80 source frames")
    grid = video.astype("float32").reshape(n, 8, 12, 8, 12, 3).mean((2, 4)).reshape(n, 64, 3)
    # Reflect before band-limited reduction to avoid a jump at the end-to-start boundary.
    grid80 = resample(np.concatenate((grid, grid[::-1])), 160, axis=0)[:80]
    # Use identical interpolation weights for every video, independent of native count.
    u = np.linspace(0, 79, 160).astype("float32")
    j = u.astype(int)
    a = (u - j).astype("float32")[:, None, None]
    return grid80[j] * (1 - a) + grid80[np.minimum(j + 1, 79)] * a
