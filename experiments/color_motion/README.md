# Color-motion and rPPG fusion

This runner trains a separate detector per dataset. The shared code fits a visual and RhythmFormer kernel ensemble, learns a color-motion classifier, and chooses how much of that signal to add on validation data. All scores rank videos by evidence of visual manipulation. The outputs do not measure heart-rate accuracy.

## Start here

Run these commands from the repository root. Python 3.10 or 3.11 works with the portable CPU dependency set. The synthetic check needs no videos, GPU, credentials or pretrained encoders.

```bash
cd experiments/color_motion
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py demo --out runs/demo
```

Each invocation expects a fresh output path. `metrics/scores.csv` reports video AUROC in percent, paired changes in percentage points and source-group bootstrap intervals. `metrics/predictions.csv` has per-video scores. The demo exercises fitting, checkpoint reload and evaluation on generated arrays. Its scores have no benchmark meaning.

## Reproduce the existing experiments

For the original experiment owner, activate the existing rPPG environment and run from this directory. Set `PROJECT` to the private detector folder containing the five original run directories. Keep it separate from this Git checkout.

```bash
export PROJECT=/path/to/rPPG-TalkingFace-Detector
COMPARE_ORIGINAL=1 bash run_all.sh "$PROJECT" runs/reproduction
```

The script uses the current Python environment and writes to a new directory. Set `PYTHON` to an interpreter path if needed. It trains FakeAVCeleb, FF++ with both profiles, DF26, its 80-sample control and Celeb-DF++. The last fit uses CUDA by default. Set `CDF_DEVICE=cpu` for a much slower CPU-only fit. The full Celeb-DF++ solve uses dense matrices and needs substantial RAM. The original run used a 24 GB GPU. The main adaptive model stays on CPU.

To run one experiment, choose a command below. The controls and the full FF++ follow-up have separate output columns or directories.

```bash
python run.py train fav   --project "$PROJECT" --out runs/fav
python run.py train ff    --project "$PROJECT" --out runs/ff --ff-full
python run.py train clean --project "$PROJECT" --out runs/df26
python run.py train clean --project "$PROJECT" --out runs/df26-80 --uniform
python run.py train cdf   --project "$PROJECT" --out runs/cdf --gpu
```

The importer in [banks.py](banks.py) joins the private base, regional, per-dataset, FF++ and color-motion arrays by video ID. It reads owned files without following symlinks. `--compare-original` checks held-out predictions against the earlier records **after** fitting. It expects the original numerical environment and a maximum absolute score error of 0.0005. For the historical Linux Python 3.8.20 package versions see [requirements-replay.txt](requirements-replay.txt). The original CUDA color fit used PyTorch 1.13.1 with CUDA 11.7. Different BLAS implementations and package versions can change rankings.

## Prepare data on a new machine

This repository includes code and a small fixed waveform readout. Obtain the datasets and any gated encoder weights separately. The private videos, identity lists, feature banks, labels for the new experiments and learned per-dataset models stay outside Git. Existing repository manifests describe earlier experiments. Exact reproduction of the matched subsets requires the original split records and feature caches.

| Tag | Data and grouping unit | Train / validation / test videos | Window selection |
|---|---|---:|---|
| `fav` | FakeAVCeleb, source identity, visual label | 280 / 60 / 59 | 160 samples, stride 80 and final tail |
| `ff` | FF++ C23, original source pair | 689 / 136 / 134 | One centered window, five manipulation methods |
| `clean` | DF26, original source clip | 1491 / 182 / 196 | Stride 80 and final tail, seven overlapping training videos excluded |
| `cdf` | Celeb-DF++, identity | 8235 / 1586 / 2236 | First complete 160 frames, 41 / 9 / 9 identities |

Use one CSV row per local video. Video paths are relative to the CSV or absolute. Preserve the original video order for seeded folds and anchor draws. Assign a common group to related real and manipulated examples. Each split must contain both classes. With the original caches you can export an **unpublished** split template and fill its video paths.

```bash
python export_splits.py fav --project "$PROJECT" --out data/videos.csv
```

```csv
video_id,video_path,label,split,group,method
clip01,clips/a.mp4,0,train,source01,real
clip02,clips/b.mp4,1,train,source01,faceswap
```

The two rows illustrate the schema. Training needs at least five independent training groups plus disjoint validation and test groups. For inference with new videos, supply only video_id and video_path.

### Start with raw videos

Use a separate Python 3.10 or 3.11 extraction environment. The setup script fetches the exact upstream RhythmFormer revision used in the experiments, including its attention layers, and verifies the UBFC checkpoint already in this repository. The first extraction needs the ImageNet ResNet18 weights and the MediaPipe short-range face detector. PyTorch and MediaPipe may fetch these if absent. FF++ additionally needs a locally authorized `facebook/dinov3-vits16-pretrain-lvd1689m` snapshot including its processor.

```bash
python -m pip install -r requirements-video.txt
bash setup_backbone.sh
python extract.py fav --videos data/videos.csv --rhythmformer .local/RhythmFormer --out data/fav
python run.py prepare fav --manifest data/fav/windows.csv --out data/fav.npz
python run.py train fav --bank data/fav.npz --out runs/fav-local
python run.py order fav --model runs/fav-local --manifest data/fav/windows.csv --out runs/order
```

For FF++ pass `--dino /path/to/snapshot` to extraction. To include the full detector, pass `--ff-full` to all three stages (extract, prepare, train). For the DF26 common-length experiment pass `--uniform` to **prepare** with the native lip crops and train a fresh model on the resulting bank. The raw path processes the supplied eligible videos. Missing detections or unusable inputs can require a revised manifest. Decoder, tracking and encoder differences can affect results. Use the exact cached inputs for a score-by-score comparison.

### Start with aligned windows

Skip extraction if you have the arrays below. Provide one row per window in the manifest. Repeat the same video_id, label, group, split and optional method for each window. The runner averages descriptors per video before fitting. All streams must come from the same person and time range.

| Field | NumPy array |
|---|---|
| crop_path | Native 60–160 × 96 × 96 × 3 uint8 RGB lip crops before temporal interpolation |
| latent_path | 64 × 160 × 8 × 8 RhythmFormer spatial latent |
| wave_path | 160-sample waveform matching the latent readout |
| lip_path | 160 × 512 ResNet18 lip embedding |
| dino_path, small_path, face_path | FF++ only, each 160 × 384 DINOv3 native lip, low-resolution lip and face |
| resface_path | Extra 160 × 512 ResNet18 face stream for FF++ full |

```bash
python run.py prepare fav --manifest data/new/windows.csv --out data/new.npz
python run.py score fav --bank data/new.npz --model runs/fav-local --out runs/new-scores.csv
```

For scoring, omit label, split, group and method together. The score command ranks every input video. Keep the trained directory intact, including the validation lock under metrics.

## Reading the ablations

* **base_r, vision, interaction and base** are the earlier standalone rhythm, visual, joint-kernel and adaptive scores on the same videos.
* **color, luminance, motion, latent, motion+latent, lip and joint** are separately fitted controls. Motion includes chromatic changes, luminance and local temporal statistics over an 8 × 8 lip grid. The latent input contains regional RhythmFormer descriptors. The joint head adds lip appearance.
* **fusion** is the primary detector. Validation may select a fixed, uncertainty-gated or disabled residual. **enhanced** adds a correction to the rhythm baseline. The optional **ff_full** and **ff_corrected** outputs use extra aligned FF++ texture and appearance features. Report them separately from fusion.
* Five group-held-out training folds and the validation split set probe weights. The final fit uses training plus validation with locked choices. The scorer reports ranking scores without independently calibrated thresholds. Paired 95% intervals use 5,000 complete-group bootstrap draws.
* The frame-order command compares unmodified windows, permuted 20-frame blocks, shuffled frames and reversal. For Celeb-DF++ it uses all eligible real test videos and 12 fake examples per test identity. Keep the original test order for repeatability.
* DF26 has a strong frame-count confound. The 80-sample control applies reflected band-limited resampling to the RGB grid and then the same 160-sample interpolation to every clip. Other frozen streams are unchanged. Timing sensitivity alone cannot establish a physiological cause. The matched splits were previously inspected and are exploratory.
