"""Additional view-specific FF++ crops."""

import cv2
import numpy as np
from crop import LIP_IDS

LIP_LANDMARKS = LIP_IDS
CROP_SIZE = 96
CROP_RATIO = 1.8


def detect_lip_box(frame, face_mesh):
    h, w = frame.shape[:2]
    result = face_mesh.process(frame)

    if not result.multi_face_landmarks:
        return None

    lm = result.multi_face_landmarks[0].landmark

    points = np.array([[lm[i].x * w, lm[i].y * h] for i in LIP_IDS])

    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    size = max(x2 - x1, y2 - y1) * CROP_RATIO
    size = max(size, 16)

    return np.array(
        [int(cx - size / 2), int(cy - size / 2), int(cx + size / 2), int(cy + size / 2)],
        dtype=np.float32,
    )


def recover_boxes(boxes):
    """
    Interpolate missing bounding boxes between detected frames.
    Leading/trailing missing frames use nearest valid box.

    Return None if no box was detected anywhere.
    """
    valid = np.array([i for i, box in enumerate(boxes) if box is not None])

    if len(valid) == 0:
        return None

    coordinates = np.stack([boxes[i] for i in valid])
    positions = np.arange(len(boxes))

    recovered = np.stack([np.interp(positions, valid, coordinates[:, j]) for j in range(4)], axis=1)

    return recovered


def extract_lip_crops(frames, face_mesh):
    boxes = [detect_lip_box(frame, face_mesh) for frame in frames]

    n_total = len(boxes)
    n_detected = sum(box is not None for box in boxes)
    detection_rate = n_detected / n_total

    if n_detected == 0:
        return None, {
            "n_frames": n_total,
            "n_detected": 0,
            "n_missing": n_total,
            "detection_rate": 0.0,
        }

    recovered = recover_boxes(boxes)
    crops = []

    for frame, box in zip(frames, recovered):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box.astype(int)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            raise RuntimeError("Invalid recovered lip box")

        crop = cv2.resize(
            frame[y1:y2, x1:x2], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR
        )
        crops.append(crop)

    return np.stack(crops), {
        "n_frames": n_total,
        "n_detected": n_detected,
        "n_missing": n_total - n_detected,
        "detection_rate": detection_rate,
    }


FACE_EXPAND = 1.25
FACE_SIZE = 224


def detect_face_box(frame, face_mesh):
    h, w = frame.shape[:2]
    result = face_mesh.process(frame)

    if not result.multi_face_landmarks:
        return None

    landmarks = result.multi_face_landmarks[0].landmark
    points = np.array([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)

    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    size = max(x2 - x1, y2 - y1) * FACE_EXPAND
    size = max(size, 32)

    return np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2], dtype=np.float32)


def recover_face_boxes(boxes):
    valid = np.array([i for i, box in enumerate(boxes) if box is not None])

    if len(valid) == 0:
        return None

    known = np.stack([boxes[i] for i in valid])
    positions = np.arange(len(boxes))

    return np.stack([np.interp(positions, valid, known[:, j]) for j in range(4)], axis=1)


def crop_square(frame, box):
    h, w = frame.shape[:2]

    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    size = max(box[2] - box[0], box[3] - box[1])

    x1 = int(round(cx - size / 2))
    y1 = int(round(cy - size / 2))
    x2 = int(round(cx + size / 2))
    y2 = int(round(cy + size / 2))

    left = max(0, -x1)
    top = max(0, -y1)
    right = max(0, x2 - w)
    bottom = max(0, y2 - h)

    if left or top or right or bottom:
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)

    x1 += left
    x2 += left
    y1 += top
    y2 += top

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        raise RuntimeError("Empty face crop")

    return cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LINEAR)


def extract_face_crops(frames, face_mesh):
    boxes = [detect_face_box(frame, face_mesh) for frame in frames]

    n_total = len(boxes)
    n_detected = sum(b is not None for b in boxes)

    quality = {
        "n_frames": n_total,
        "n_detected": n_detected,
        "n_missing": n_total - n_detected,
        "detection_rate": n_detected / max(n_total, 1),
    }

    recovered = recover_face_boxes(boxes)
    if recovered is None:
        return None, quality

    crops = np.stack([crop_square(frame, box) for frame, box in zip(frames, recovered)])

    return crops, quality


def lip_crops(frames, mesh, size, scale):
    crops, previous_box, detections = [], None, 0
    for rgb in frames:
        h, w = rgb.shape[:2]
        result = mesh.process(rgb)
        if result.multi_face_landmarks:
            landmarks = result.multi_face_landmarks[0].landmark
            xy = np.asarray(
                [(landmarks[i].x * w, landmarks[i].y * h) for i in LIP_LANDMARKS], dtype=np.float32
            )
            x1, y1 = xy.min(axis=0)
            x2, y2 = xy.max(axis=0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            side = max(x2 - x1, y2 - y1) * scale
            side = max(side, 16.0)
            previous_box = (
                int(cx - side / 2),
                int(cy - side / 2),
                int(cx + side / 2),
                int(cy + side / 2),
            )
            detections += 1
        if previous_box is None:
            crops.append(None)
            continue
        x1, y1, x2, y2 = previous_box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            crops.append(None)
            continue
        patch = rgb[y1:y2, x1:x2]
        crops.append(cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR))
    good = [i for i, x in enumerate(crops) if x is not None]
    if not good:
        raise RuntimeError("No lips detected")
    for i in range(good[0]):
        crops[i] = crops[good[0]].copy()
    return np.stack(crops), detections / len(frames)


def full_face_crops(frames, mesh, size, scale):
    crops, previous_box, detections = [], None, 0
    for rgb in frames:
        h, w = rgb.shape[:2]
        result = mesh.process(rgb)
        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            xy = np.asarray([(pt.x * w, pt.y * h) for pt in lm], dtype=np.float32)
            x1, y1 = np.min(xy, axis=0)
            x2, y2 = np.max(xy, axis=0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            side = max(x2 - x1, y2 - y1) * scale
            previous_box = (cx, cy, side)
            detections += 1
        if previous_box is None:
            crops.append(None)
            continue
        cx, cy, side = previous_box
        # Pad at edges instead of squashing a non-square clipped crop.
        x1 = int(round(cx - side / 2))
        x2 = int(round(cx + side / 2))
        y1 = int(round(cy - side / 2))
        y2 = int(round(cy + side / 2))
        x1c, x2c = max(0, x1), min(w, x2)
        y1c, y2c = max(0, y1), min(h, y2)
        if x2c <= x1c or y2c <= y1c:
            crops.append(None)
            continue
        patch = rgb[y1c:y2c, x1c:x2c]
        patch = cv2.copyMakeBorder(
            patch, y1c - y1, y2 - y2c, x1c - x1, x2 - x2c, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        crops.append(cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR))
    good = [i for i, x in enumerate(crops) if x is not None]
    if not good:
        raise RuntimeError("No faces detected")
    # Fill leading missed detections using first valid crop; other gaps use previous box.
    for i in range(good[0]):
        crops[i] = crops[good[0]].copy()
    return np.stack(crops), detections / len(frames)
