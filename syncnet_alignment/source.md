# FakeAVCeleb 实验代码摘录

以下代码来自生成 `original_fusion` 输入的三个源文件，保留了原始逻辑和行号范围。这里用于核对实现，独立运行请用 [align.py](align.py)。

## 1. 窗口和时间戳

预处理脚本从 `evaluate_df26_resnet.py` 导入窗口、解码和双分支处理函数。两条分支使用同一组起始帧。

`fakeavceleb_eval/preprocess.py` · L20–31

```python
import extract_waveforms as ew
from evaluate_df26_resnet import (
    RhythmFormerLatent,
    window_starts,
    video_frames,
    lip_crops,
    get_lip_window,
    encode_lips,
    encode_rhythm
)

T = 160
```

`src/evaluate_df26_resnet.py` · L26–27

```python
T = 160
STRIDE = 80
```

`src/evaluate_df26_resnet.py` · L94–102

```python
def window_starts(n):
    if n < 60:
        raise ValueError(f"Only {n} native frames")
    if n < T:
        return [0]
    starts = list(range(0, n-T+1, STRIDE))
    if starts[-1] != n-T:
        starts.append(n-T)
    return starts
```

`src/evaluate_df26_resnet.py` · L105–118

```python
def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No decoded frames: {path}")
    return frames
```

`fakeavceleb_eval/preprocess.py` · L102–112

```python
cap = cv2.VideoCapture(str(path))
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

if not np.isfinite(fps) or fps <= 0:
    raise ValueError(f"Invalid FPS: {fps}")

frames = video_frames(path)
native_frames = len(frames)
starts = window_starts(native_frames)
expected = len(starts)
```

`fakeavceleb_eval/preprocess.py` · L191–211

```python
end = min(start + T, native_frames)

records.append({
    **row,
    "video_id": sid,
    "video_path": str(path),
    "label": int(row["video_fake"]),
    "window_id": f"{sid}_w{j:03d}",
    "window_idx": j,
    "start_frame": start,
    "end_frame": end,
    "start_sec": start / fps,
    "end_sec": end / fps,
    "fps": fps,
    "native_frames": native_frames,
    "window_native_frames": end - start,
    "resampled": int(end - start < T),
    "original_lip_path": str(lip_paths[j]),
    "original_latent_path": str(latent_paths[j]),
    "original_waveform_path": str(wave_paths[j])
})
```

## 2. 固定人脸框

`fakeavceleb_eval/preprocess.py` · L75–77

```python
face_detector = ew.build_face_detector(
    PROJECT / "data/blaze_face_short_range.tflite"
)
```

`src/evaluate_df26_resnet.py` · L207–214

```python
@torch.inference_mode()
def encode_rhythm(path, start, face_detector,
                  extractor, rhythmformer, device):
    x, fps = ew.video_to_tensor(
        path,face_detector,n_frames=T,size=128,
        expand_coef=1.5,min_native_frames=60,
        start_frame=start
    )
```

`src/extract_waveforms.py` · L77–91

```python
def build_face_detector(model_path):

    if not Path(model_path).exists():
        url = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
               "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
        print(f"Downloading face detector model...")
        urllib.request.urlretrieve(url, model_path)

    detector = mp_vision.FaceDetector.create_from_options(
        mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=0.5,
        )
    )
    return detector
```

`src/extract_waveforms.py` · L94–159

```python
def video_to_tensor(path, face_detector, n_frames=160, size=128, expand_coef=1.5, min_native_frames=60, start_frame=0):
    """Read video, detect face, crop and normalize. Returns (tensor, fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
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
        frames = frames[start_frame:start_frame + n_frames]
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
    crops = np.stack([
        cv2.resize(f[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
        for f in frames
    ]).astype(np.float32)

    mean, std = crops.mean(), crops.std()
    if std < 1e-6:
        raise ValueError("Constant pixels — degenerate crop")
    crops = (crops - mean) / std

    tensor = torch.from_numpy(crops).permute(0, 3, 1, 2).unsqueeze(0).contiguous()
    return tensor, fps
```

## 3. 嘴部视觉分支

`fakeavceleb_eval/preprocess.py` · L138–145

```python
with mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as mesh:
    crops, failed = lip_crops(frames, mesh)
```

`src/evaluate_df26_resnet.py` · L28–33

```python
LIP_IDS = [
    61,146,91,181,84,17,314,405,321,375,291,
    185,40,39,37,0,267,269,270,409,
    78,95,88,178,87,14,317,402,318,324,308,
    191,80,81,82,13,312,311,310,415
]
```

`src/evaluate_df26_resnet.py` · L121–165

```python
def lip_crops(frames, mesh):
    crops = []
    previous_box = None
    failed = 0

    for frame in frames:
        h, w = frame.shape[:2]
        result = mesh.process(frame)
        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            points = np.array([
                [lm[i].x*w, lm[i].y*h] for i in LIP_IDS
            ])
            x1, y1 = points.min(axis=0)
            x2, y2 = points.max(axis=0)
            cx, cy = (x1+x2)/2, (y1+y2)/2
            size = max(max(x2-x1, y2-y1)*1.2, 16)
            box = (
                int(cx-size/2), int(cy-size/2),
                int(cx+size/2), int(cy+size/2)
            )
        else:
            box = previous_box

        if box is None:
            failed += 1
            crops.append(np.zeros((96,96,3), dtype=np.uint8))
            continue

        x1,y1,x2,y2 = box
        x1,y1 = max(0,x1),max(0,y1)
        x2,y2 = min(w,x2),min(h,y2)
        if x2 <= x1 or y2 <= y1:
            failed += 1
            crops.append(np.zeros((96,96,3), dtype=np.uint8))
            continue

        crop = cv2.resize(
            frame[y1:y2,x1:x2], (96,96),
            interpolation=cv2.INTER_LINEAR
        )
        crops.append(crop)
        previous_box = box

    return np.stack(crops), failed
```

`src/evaluate_df26_resnet.py` · L168–180

```python
def get_lip_window(crops, start):
    if len(crops) >= T:
        return crops[start:start+T]
    positions = np.linspace(0,len(crops)-1,T)
    result = []
    for p in positions:
        a = int(np.floor(p))
        b = min(a+1,len(crops)-1)
        alpha = p-a
        image = (1-alpha)*crops[a].astype(np.float32)
        image += alpha*crops[b].astype(np.float32)
        result.append(np.clip(image,0,255).astype(np.uint8))
    return np.stack(result)
```

`src/evaluate_df26_resnet.py` · L184–204

```python
def encode_lips(crops, encoder, device, batch_size):
    mean = torch.tensor(
        [0.485,0.456,0.406],device=device
    ).view(1,3,1,1)
    std = torch.tensor(
        [0.229,0.224,0.225],device=device
    ).view(1,3,1,1)
    outputs = []
    for i in range(0,len(crops),batch_size):
        x = torch.from_numpy(crops[i:i+batch_size]).to(device)
        x = x.permute(0,3,1,2).float()/255.0
        x = F.interpolate(
            x,size=(224,224),mode="bilinear",
            align_corners=False
        )
        features = encoder((x-mean)/std)
        outputs.append(features.half().float().cpu().numpy())
    result = np.concatenate(outputs)
    if result.shape != (T,512):
        raise ValueError(f"Invalid lip shape: {result.shape}")
    return result.astype(np.float16)
```

## 源文件 SHA-256

- `fakeavceleb_eval/preprocess.py` · `8d4c9ce5de9470137c02402d16b30e39246b8f4c05b8630cdaccf5bab69336b5`
- `src/evaluate_df26_resnet.py` · `690c9217ebe541620c01e8cf90c77dd77d64911a1a8206404e68576ba0cf3aa3`
- `src/extract_waveforms.py` · `e0f812b23a6df5de351e24fa58bf6516950c173f9eb935d6354b18fa5e8b1100`
