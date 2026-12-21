"""Optional extraction of window arrays from locally authorized videos."""

import argparse
import csv
from pathlib import Path

import numpy as np
from crop import crop, get_lip_window, window_starts


def select(tag, n):
    if tag == "ff":
        if n < 60:
            raise ValueError("Too few frames")
        return [max(0, (n - 160) // 2)]
    if tag == "cdf":
        if n < 160:
            raise ValueError("Celeb-DF++ needs a complete window")
        return [0]
    return window_starts(n)


def decode(path, tag, mesh):
    import cv2

    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise IOError(path)
    frames = []
    try:
        if tag == "ff":
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            starts = select(tag, n)
            cap.set(cv2.CAP_PROP_POS_FRAMES, starts[0])
        prev = None
        while tag not in ("ff", "cdf") or len(frames) < 160:
            ok, bgr = cap.read()
            if not ok:
                break
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if tag != "ff":
                im, prev, _, _ = crop(im, mesh, prev)
            frames.append(im)
    finally:
        cap.release()
    if tag == "ff":
        if len(frames) != min(160, n):
            raise ValueError("FF++ window truncated")
        return frames, starts
    return np.stack(frames), select(tag, len(frames))


def dino_views(frames, lip, mesh_factory, model, processor, device, batch):
    import torch
    import ff_crops

    if len(frames) != 160:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 160).round().astype(int)]
    with mesh_factory() as mesh:
        big, _ = ff_crops.lip_crops(frames, mesh, 224, 1.8)
    with mesh_factory() as mesh:
        face, _ = ff_crops.full_face_crops(frames, mesh, 224, 1.2)
    results = {}
    with torch.inference_mode():
        for k, images in [("small", lip), ("dino", big), ("face", face)]:
            options = {} if k == "small" else dict(do_resize=False, do_center_crop=False)
            cols = []
            for i in range(0, 160, batch):
                pix = processor(images=list(images[i : i + batch]), return_tensors="pt", **options)[
                    "pixel_values"
                ]
                feature = model(pixel_values=pix.to(device)).pooler_output
                cols.append(feature.float().cpu().numpy())
            arr = np.concatenate(cols)
            if arr.shape != (160, 384):
                raise ValueError("Expected DINOv3 ViT-S/16")
            results[k] = arr.astype(np.float16)
    return results


def extract(args):
    import cv2
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    import mediapipe as mp
    import encoders as enc
    import ff_crops

    cv2.setNumThreads(1)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def new_mesh():
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    with args.videos.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("One row per unique video required")
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.tag == "ff":
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained(args.dino, local_files_only=True)
        dino = (
            AutoModel.from_pretrained(args.dino, local_files_only=True, use_safetensors=True)
            .to(device)
            .eval()
        )
    rhythm = enc.load_rhythmformer(args.rhythmformer.resolve(), device)
    latent_model = enc.RhythmFormerLatent(rhythm).to(device).eval()
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    net = net.to(device).eval()
    args.out.mkdir(parents=True)
    detector = enc.build_face_detector(args.out / "blaze_face_short_range.tflite")
    writer = None
    try:
        with (args.out / "windows.csv").open("x", newline="", encoding="utf8") as f:
            for index, row in enumerate(rows):
                path = args.videos.parent / row["video_path"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                with new_mesh() as mesh:
                    frames, starts = decode(path, args.tag, mesh)
                if args.tag == "ff":
                    with new_mesh() as mesh:
                        native, quality = ff_crops.extract_lip_crops(frames, mesh)
                    if native is None or quality["detection_rate"] < 0.90:
                        raise ValueError("Insufficient lip detections")
                for j, start in enumerate(starts):
                    if args.tag != "ff":
                        native = frames[start : start + 160]
                    lip = get_lip_window(native, 0)
                    latent, wave = enc.encode_rhythm(
                        path, start, detector, latent_model, rhythm, device
                    )
                    arrays = dict(
                        crop=native,
                        lip=enc.encode_lips(lip, net, device, args.batch),
                        latent=latent,
                        wave=wave,
                    )
                    if args.tag == "ff":
                        arrays.update(
                            dino_views(frames, lip, new_mesh, dino, proc, device, args.batch)
                        )
                        if args.ff_full:
                            with new_mesh() as mesh:
                                face, _ = ff_crops.extract_face_crops(frames, mesh)
                            if face is None:
                                raise ValueError("No face detected")
                            arrays["resface"] = enc.encode_lips(
                                get_lip_window(face, 0), net, device, args.batch
                            )
                    meta = {
                        k: row[k]
                        for k in ("video_id", "label", "split", "group", "method")
                        if k in row
                    }
                    meta.update(start_frame=start, native_frames=len(native))
                    for name, v in arrays.items():
                        rel = Path(f"video_{index:06d}") / f"{j:03d}_{name}.npy"
                        (args.out / rel).parent.mkdir(exist_ok=True)
                        np.save(args.out / rel, v, allow_pickle=False)
                        meta[name + "_path"] = str(rel)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(meta))
                        writer.writeheader()
                    writer.writerow(meta)
                    f.flush()
                print(f"{index+1}/{len(rows)} videos", flush=True)
    finally:
        detector.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=["fav", "clean", "cdf", "ff"])
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rhythmformer", type=Path, required=True)
    p.add_argument("--dino", type=Path, help="Local DINOv3 ViT-S/16 snapshot, FF++ only")
    p.add_argument("--ff-full", action="store_true")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device")
    args = p.parse_args()
    if args.tag == "ff" and not args.dino:
        p.error("FF++ requires --dino")
    if args.tag != "ff" and args.ff_full:
        p.error("--ff-full needs ff")
    extract(args)
