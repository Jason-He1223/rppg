"""Export video IDs and source-disjoint split assignments privately for a fresh rebuild."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import banks
from engine import validate


def export(project, tag, out):
    path = banks.owned(project, Path(banks.RUNS["regions"]) / (tag + "_stack.npz"))
    with np.load(path, allow_pickle=False) as z:
        d = pd.DataFrame({k: z[k] for k in banks.META})
    validate(d)
    d["video_path"] = ""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf8") as f:
        d.to_csv(f, index=False)
    print("Fill the video_path column for", len(d), "videos in", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag", choices=banks.TAGS)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    export(args.project, args.tag, args.out)
