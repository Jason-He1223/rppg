# FakeAVCeleb · SyncNet 与 rPPG 人脸窗口对齐

这份代码对应之前给出的 **FakeAVCeleb `original_fusion`** 视频分数。要对齐整脸区域，使用 **rPPG 分支的窗口固定框**。视觉分支另做逐帧嘴部裁剪。两条分支共享原视频和窗口起止帧。

- [实验源码摘录](source.md) 包括时间窗、人脸框、嘴部框和 resize 的原始实现。
- [align.py](align.py) 可用已提供的 CSV 复现人脸裁剪，也可用 BlazeFace 重新检测。它导出 RGB 帧和时间信息，SyncNet 评分仍由你原来的代码完成。
- 逐窗口 CSV 随对齐包单独提供。Git 仓库的本目录只放代码和说明。

## 先对齐时间

| 项目 | 本次实现 |
| --- | --- |
| 视频 | 按 `sample_id` 找原始 MP4，用 `sha256` 核对文件。每个窗口保留独立的 `window_id`。 |
| 帧率 | OpenCV 读原视频 FPS，按解码顺序计帧。切窗前没有统一转成 25 fps。 |
| 区间 | 从 0 计数，左闭右开 `[start_frame, end_frame)`。秒数按帧号除以该视频 FPS 计算。 |
| N ≥ 160 帧 | 从第 0 帧起每 80 帧取 160 帧。若最后一窗未覆盖结尾，补一窗 `[N-160, N)`。 |
| 60 ≤ N < 160 | 只取 `[0, N)`。rPPG 用 `np.linspace(0, N-1, 160).round().astype(int)` 重复采样。 |
| N < 60 | 跳过。原数据中有一条 57 帧的视频未进入实验。 |

例如一段 328 帧、25 fps 的视频有 4 窗，分别是 `[0,160)`、`[80,240)`、`[160,320)` 和 `[168,328)`。最后两窗高度重叠，仍各自选框。25 fps 下完整窗口为 6.4 秒，100 帧短视频只有 4 秒。

**音频用原始时间段** `[start_sec, end_sec)`。短视频重复到 160 帧只用于 rPPG 输入，不能把重复帧按原 FPS 写回并配上原音频。若 SyncNet 要求固定帧率，在同一原始时间段内重采样并保持音视频时长一致。若要严格共用人脸区域，请直接使用窗口框，跳过后续二次人脸检测或跟踪。

## 再对齐空间

1. OpenCV 解码后从 BGR 转为 RGB。每窗检查选帧后的前 30 帧。MediaPipe BlazeFace short-range 检测阈值为 0.5。遇到第一帧检出人脸就停止，在这一帧里取置信度最高的脸。未检出则该窗口失败。
2. 以检测框中心为中心，边长为 `1.5 × max(w, h)`。与图像边界相交后用 `int` 取整，不补边，靠边时实际区域可能是矩形。
3. 在原图坐标上取 `frame[y1:y2, x1:x2]`，整窗保持不变。每帧用 OpenCV `INTER_AREA` 缩放到 **128 × 128 RGB**。下一窗重新检测，跨窗没有身份跟踪。
4. RhythmFormer 对整窗所有像素和通道一起做 float32 均值、标准差归一化。SyncNet 可复用归一化前的 RGB，之后沿用自己的模型输入规范。

**嘴部支路**使用 MediaPipe FaceMesh 逐帧定位。嘴部关键点外接框按长边放大 1.2 倍，最小边长 16 像素。未检出时沿用上一个有效框，无可用框或框无效时填零。先以 `INTER_LINEAR` 缩放到 96 × 96，短视频在时间轴上做线性插值，送入 ResNet18 前再双线性缩放到 224 × 224。

## 运行

在本目录下运行。只用 CSV 时需要 Python、NumPy 和 OpenCV，无需下载检测模型、PyTorch 或训练权重。把示例的 `input.mp4` 换成对应的原始文件。输出目录请使用新目录，同名窗口会被覆盖。

```bash
python -m pip install numpy opencv-python
python align.py input.mp4 --manifest windows/test.csv --out aligned
python -m unittest -v
```

`--manifest` 会核对文件 SHA-256、尺寸、解码帧数、帧率、窗口数和时间范围。每个视频输出一份 CSV，每个窗口输出一个 NPZ。CSV 的 `det_frame` 是检测成功帧在原视频中的编号，`x2` 和 `y2` 为不包含的右、下边界。NPZ 不含音频。

```python
from pathlib import Path
import numpy as np
from align import normalize

with np.load(sorted(Path("aligned").glob("*.npz"))[0]) as win:
    rgb_native = win["rgb_native"]                 # 原时间轴，N × 128 × 128 × 3
    abs_idx = win["source_frames"]                 # 160 个原视频绝对帧号
    rgb_160 = rgb_native[abs_idx - int(win["start_frame"])]
    rppg_input = normalize(rgb_160).transpose(0, 3, 1, 2)[None]
```

没有 CSV 时，可在含 MediaPipe 的环境中自行提供检测模型。原实验使用 Python 3.8.20、NumPy 1.22.0、OpenCV 4.5.2、MediaPipe 0.10.9。脚本会校验 [BlazeFace short-range 模型](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite) 的 SHA-256。不同解码器或检测环境可能造成像素或框的细微差异，已有 CSV 时优先复用坐标。

```bash
python align.py input.mp4 --model blaze_face_short_range.tflite --out detected
```

## 对照结果

之前给出的 `fused_score` 是按 `sample_id` 对同一视频全部窗口的融合 logit 取均值后再做 sigmoid。逐窗口比较时按 `window_id` 对齐并保留失败记录。之前整段视频得到的 SyncNet 分数不能直接当成每个窗口的分数。
