"""CPU lip tracker for rebuilding the RGB stream on the original frames."""

import numpy as np

T = 160
STRIDE = 80
LIP_IDS = [
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    78,
    95,
    88,
    178,
    87,
    14,
    317,
    402,
    318,
    324,
    308,
    191,
    80,
    81,
    82,
    13,
    312,
    311,
    310,
    415,
]
LIP = LIP_IDS


def window_starts(n):
    if n < 60:
        raise ValueError(f"Only {n} native frames")
    if n < T:
        return [0]
    starts = list(range(0, n - T + 1, STRIDE))
    if starts[-1] != n - T:
        starts.append(n - T)
    return starts


def get_lip_window(crops, start):
    if len(crops) >= T:
        return crops[start : start + T]
    positions = np.linspace(0, len(crops) - 1, T)
    result = []
    for p in positions:
        a = int(np.floor(p))
        b = min(a + 1, len(crops) - 1)
        alpha = p - a
        image = (1 - alpha) * crops[a].astype(np.float32)
        image += alpha * crops[b].astype(np.float32)
        result.append(np.clip(image, 0, 255).astype(np.uint8))
    return np.stack(result)


def crop(frame, mesh, prev):
    import cv2

    h, w = frame.shape[:2]
    a = mesh.process(frame)
    box = prev
    missing = not a.multi_face_landmarks
    if not missing:
        lm = a.multi_face_landmarks[0].landmark
        xy = np.array([(lm[i].x * w, lm[i].y * h) for i in LIP])
        lo = xy.min(0)
        hi = xy.max(0)
        cx, cy = 0.5 * (lo + hi)
        s = max(1.2 * max(hi - lo), 16.0) / 2
        box = (int(cx - s), int(cy - s), int(cx + s), int(cy + s))
    if box is not None:
        a, b, c, d = box
        a, b, c, d = max(0, a), max(0, b), min(w, c), min(h, d)
        if a < c and b < d:
            return (
                cv2.resize(frame[b:d, a:c], (96, 96), interpolation=cv2.INTER_LINEAR),
                box,
                int(missing),
                0,
            )
    return np.zeros((96, 96, 3), np.uint8), prev, 1, 1
