#!/usr/bin/env bash
# Add the upstream helper layers missing from the historical project snapshot.
set -euo pipefail
cd "$(dirname "$0")"
dest=".local/RhythmFormer"
revision=7c9cea2284cecc50e267abefce711a0eb6d72b6e
weights=../../pretrained/RhythmFormer/PreTrainedModels/UBFC_cross_RhythmFormer.pth
test -f "$weights" || { echo "Clone this repository with pretrained/ included." >&2; exit 1; }
mkdir -p .local
if [ ! -e "$dest" ]; then
    git init -q "$dest"
    git -C "$dest" remote add origin https://github.com/zizheng-guo/rhythmformer.git
fi
[ "$(git -C "$dest" remote get-url origin)" = "https://github.com/zizheng-guo/rhythmformer.git" ] || exit 2
if ! git -C "$dest" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$dest" fetch --depth 1 origin "$revision"
fi
git -C "$dest" checkout --detach "$revision"
test -f "$dest/neural_methods/model/base/video_bra.py"
test -f "$dest/neural_methods/model/base/rrsda.py"
python3 - "$weights" "$dest" <<'PY'
from pathlib import Path
import hashlib,shutil,sys
weights=Path(sys.argv[1])
dest=Path(sys.argv[2])
if hashlib.sha256(weights.read_bytes()).hexdigest()!='82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656':
    raise SystemExit('Unexpected UBFC checkpoint. Verify your clone.')
target=dest/'PreTrainedModels'/weights.name
target.parent.mkdir(exist_ok=True)
if not target.exists():shutil.copyfile(weights,target)
if target.read_bytes()!=weights.read_bytes():raise SystemExit('Existing checkpoint differs. Use a clean setup directory.')
print('Ready',dest)
PY
