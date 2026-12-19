"""Reproduce the FakeAVCeleb rPPG face crop and expose the original A/V interval."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

T = 160
STRIDE = 80
MODEL_SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"


def window_starts(n):
    if n < 60:
        raise ValueError(f"Only {n} native frames")
    if n < T:
        return [0]
    starts = list(range(0, n-T+1, STRIDE))
    if starts[-1] != n-T:
        starts.append(n-T)
    return starts


def source_indices(n, start):
    if n < T:
        return np.linspace(0, n - 1, T).round().astype(int)
    return np.arange(start, start + T)


def expanded_box(bb, width, height):
    cx = bb.origin_x + bb.width / 2
    cy = bb.origin_y + bb.height / 2
    side = max(bb.width, bb.height) * 1.5
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
            int(min(width, cx + side / 2)), int(min(height, cy + side / 2)))


def first_face(detector, frames, indices):
    import mediapipe as mp
    for i in indices[:30]:
        frame = frames[i]
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
        if result.detections:
            det = max(result.detections, key=lambda d: d.categories[0].score)
            h, w = frame.shape[:2]
            return int(i), expanded_box(det.bounding_box, w, h)
    raise ValueError("No face detected in first 30 frames")


def make_detector(model):
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    if sha256(model) != MODEL_SHA256:
        raise ValueError("BlazeFace file differs from the experiment model")
    return vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(model)),
        min_detection_confidence=0.5,
    ))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {fps}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames, fps


def crop_rgb(frames, box):
    x1, y1, x2, y2 = box
    h, w = frames[0].shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Invalid box {box} for {w}x{h}")
    return np.stack([
        cv2.resize(f[y1:y2, x1:x2], (128, 128), interpolation=cv2.INTER_AREA)
        for f in frames
    ])


def normalize(rgb):
    """RhythmFormer only. Shape remains T,H,W,C until the torch permutation."""
    x = rgb.astype(np.float32)
    mean, std = x.mean(), x.std()
    if std < 1e-6:
        raise ValueError("Constant pixels — degenerate crop")
    return (x - mean) / std


def check_row(row, meta):
    for key in meta:
        if key in ("start_sec", "end_sec", "fps"):
            matches = abs(float(row[key]) - meta[key]) < 1e-6
        else:
            matches = row[key] == str(meta[key])
        if not matches:
            raise ValueError(f"{meta['window_id']}: {key} differs from manifest")


def windows(path, rows=None, detector=None):
    """Yield metadata, native RGB crops and the absolute source index of each model frame."""
    if (rows is None) == (detector is None):
        raise ValueError("Provide a manifest or a detector")
    digest = sha256(path)
    if rows is not None:
        rows = [r for r in rows if r["sha256"] == digest]
        if not rows:
            raise ValueError("No matching video SHA-256. Use the original MP4 and correct split.")
        rows.sort(key=lambda r: int(r["window_idx"]))
        sid = rows[0]["sample_id"]
    else:
        sid = path.stem
    frames, fps = decode(path)
    n = len(frames)
    starts = window_starts(n)
    if rows is not None and len(rows) != len(starts):
        raise ValueError("Window count differs from manifest")
    h, w = frames[0].shape[:2]
    for j, start in enumerate(starts):
        end = min(start + T, n)
        indices = source_indices(n, start)
        meta = dict(sample_id=sid, window_id=f"{sid}_w{j:03d}", window_idx=j,
                    sha256=digest, fps=fps, native_frames=n, width=w, height=h,
                    start_frame=start, end_frame=end, start_sec=start / fps,
                    end_sec=end / fps, window_native_frames=end-start,
                    resampled=int(n < T))
        if rows is None:
            det, box = first_face(detector, frames, indices)
        else:
            row = rows[j]
            check_row(row, meta)
            det = int(row["det_frame"])
            if det not in indices[:30]:
                raise ValueError("Detection frame outside search range")
            box = tuple(int(row[k]) for k in ("x1", "y1", "x2", "y2"))
        meta.update(det_frame=det, x1=box[0], y1=box[1], x2=box[2], y2=box[3])
        native = crop_rgb(frames[start:end], box)
        model_rgb = native[indices - start]
        normalize(model_rgb)  # Match the model's constant-pixel rejection.
        yield meta, native, indices


def export(args, rows=None, detector=None):
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for meta, rgb, source in windows(args.video, rows, detector):
        start = meta["start_frame"]
        # Preserve native time for SyncNet. Duplicate frames only for the rPPG view.
        np.savez(args.out / (meta["window_id"] + ".npz"),
                 rgb_native=rgb, source_frames=source, fps=meta["fps"],
                 start_frame=start, end_frame=meta["end_frame"],
                 bbox_xyxy=[meta[k] for k in ("x1", "y1", "x2", "y2")])
        records.append(meta)
    with (args.out / (records[0]["sample_id"] + ".csv")).open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Exported {len(records)} window(s) to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Original MP4, one video per call")
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--manifest", type=Path, help="Replay the matching CSV rows by file SHA-256")
    how.add_argument("--model", type=Path, help="Re-detect using the experiment BlazeFace .tflite")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.manifest:
        with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
            export(args, rows=list(csv.DictReader(stream)))
    else:
        with make_detector(args.model) as detector:
            export(args, detector=detector)


if __name__ == "__main__":
    main()
