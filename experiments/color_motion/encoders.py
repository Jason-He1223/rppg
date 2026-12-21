"""Optional raw video feature extraction. Use only locally authorized model weights."""

import sys
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from crop import T


def load_rhythmformer(repo_dir, device):
    repo = Path(repo_dir)
    weights = repo / "PreTrainedModels" / "UBFC_cross_RhythmFormer.pth"
    assert (
        repo.exists()
    ), f"RhythmFormer repo not found at {repo}. Set --rhythmformer to the checkout containing the checkpoint."
    assert weights.exists(), f"Weights not found at {weights}"

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from neural_methods.model.RhythmFormer import RhythmFormer

    model = RhythmFormer()

    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)
    assert (
        not missing and not unexpected
    ), f"State dict mismatch — missing: {missing[:3]}, unexpected: {unexpected[:3]}"

    model = model.to(device).eval()
    print(
        f"RhythmFormer loaded on {device} | "
        f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M"
    )
    return model


def build_face_detector(model_path):

    if not Path(model_path).exists():
        url = (
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
        )
        print("Downloading face detector model...")
        urllib.request.urlretrieve(url, model_path)

    detector = mp_vision.FaceDetector.create_from_options(
        mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=0.5,
        )
    )
    return detector


def video_to_tensor(
    path,
    face_detector,
    n_frames=160,
    size=128,
    expand_coef=1.5,
    min_native_frames=60,
    start_frame=0,
):
    """Read video, detect face, crop and normalize. Returns (tensor, fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < start_frame + n_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    n_native = len(frames)
    if n_native < min_native_frames:
        raise ValueError(f"Video too short: {n_native} frames (min {min_native_frames})")

    # Select frames for this window
    if start_frame > 0:
        # Windowed extraction: slice exact segment
        frames = frames[start_frame : start_frame + n_frames]
    elif n_native < n_frames:
        # Short video: upsample via linspace to preserve temporal phase
        idx = np.linspace(0, n_native - 1, n_frames).round().astype(int)
        frames = [frames[i] for i in idx]
    else:
        frames = frames[:n_frames]

    # Face detection on first 30 frames
    bbox = None
    for frame in frames[:30]:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = face_detector.detect(mp_img)
        if not result.detections:
            continue
        det = max(result.detections, key=lambda d: d.categories[0].score)
        bb = det.bounding_box
        h, w = frame.shape[:2]
        cx = bb.origin_x + bb.width / 2
        cy = bb.origin_y + bb.height / 2
        side = max(bb.width, bb.height) * expand_coef
        x1 = int(max(0, cx - side / 2))
        y1 = int(max(0, cy - side / 2))
        x2 = int(min(w, cx + side / 2))
        y2 = int(min(h, cy + side / 2))
        bbox = (x1, y1, x2, y2)
        break

    if bbox is None:
        raise ValueError("No face detected in first 30 frames")

    x1, y1, x2, y2 = bbox
    crops = np.stack(
        [cv2.resize(f[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA) for f in frames]
    ).astype(np.float32)

    mean, std = crops.mean(), crops.std()
    if std < 1e-6:
        raise ValueError("Constant pixels — degenerate crop")
    crops = (crops - mean) / std

    tensor = torch.from_numpy(crops).permute(0, 3, 1, 2).unsqueeze(0).contiguous()
    return tensor, fps


class RhythmFormerLatent(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.inference_mode()
    def forward(self, x):
        n, d, c, h, w = x.shape
        x = self.model.Fusion_Stem(x)
        x = x.view(n, d, 64, h // 4, w // 4)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = self.model.patch_embedding(x)
        for stage in self.model.stages:
            x = stage(x)
        return x


@torch.inference_mode()
def encode_lips(crops, encoder, device, batch_size):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outputs = []
    for i in range(0, len(crops), batch_size):
        x = torch.from_numpy(crops[i : i + batch_size]).to(device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        features = encoder((x - mean) / std)
        outputs.append(features.half().float().cpu().numpy())
    result = np.concatenate(outputs)
    if result.shape != (T, 512):
        raise ValueError(f"Invalid lip shape: {result.shape}")
    return result.astype(np.float16)


@torch.inference_mode()
def encode_rhythm(path, start, face_detector, extractor, rhythmformer, device):
    x, fps = video_to_tensor(
        path,
        face_detector,
        n_frames=T,
        size=128,
        expand_coef=1.5,
        min_native_frames=60,
        start_frame=start,
    )
    latent = extractor(x.to(device))
    latent_np = latent.cpu().numpy().astype(np.float16)

    latent32 = torch.from_numpy(latent_np.astype(np.float32)).to(device)
    waveform = rhythmformer.ConvBlockLast(latent32.mean(dim=(-1, -2)))
    waveform_np = waveform.float().cpu().numpy().reshape(-1)
    if latent_np.shape != (1, 64, 160, 8, 8):
        raise ValueError(f"Invalid latent: {latent_np.shape}")
    if waveform_np.shape != (160,):
        raise ValueError(f"Invalid waveform: {waveform_np.shape}")
    return latent_np[0], waveform_np.astype(np.float32)
