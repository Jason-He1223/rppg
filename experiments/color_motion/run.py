"""Portable entry point for the four independent color-motion experiments."""

import argparse
import json
import os
from pathlib import Path

for name in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[name] = os.environ.get("RPPG_THREADS", "1")
import numpy as np
import pandas as pd
import adaptive
import heads
import banks
import engine


def demo():
    """Small, fully synthetic paired dataset. Exercise both fits without any external data."""
    rng = np.random.default_rng(3001)
    records = []
    for i in range(24):
        split = "train" if i < 14 else ("val" if i < 19 else "test")
        for y in (0, 1):
            records.append(
                dict(
                    video_id=f"sample{i}_{y}", group=f"pair{i}", split=split, label=y, method="demo"
                )
            )
    d = pd.DataFrame(records)

    def component():
        return (
            rng.normal(size=(len(d), 12))
            + d.label.to_numpy()[:, None] * rng.normal(0, 0.15, size=12)
        ).astype("float32")

    x = {k: component() for k in sorted(adaptive.allkeys(["lip"]))}
    cm = {k: component() for k in heads.C}
    cm.update({k: x[k] for k in heads.V})
    cm.update({k: x[k[3:]] for k in heads.R})
    return d, x, cm, None


def verify_original(p, project, tag, uniform, full):
    directory = Path(banks.RUNS["color"]) / ("df26_80" if uniform else "") / "metrics"

    def compare(name, cols):
        prev = pd.read_csv(
            banks.owned(project, directory / name),
            dtype={"video_id": str},
            float_precision="round_trip",
        )
        if not prev.video_id.is_unique or set(prev.video_id) != set(p.video_id):
            raise ValueError("Reference test videos differ")
        prev = prev.set_index("video_id").loc[p.video_id]
        if not np.array_equal(prev.label, p.label):
            raise ValueError("Label mismatch")
        for new, old in cols.items():
            error = np.max(np.abs(p[new].to_numpy() - prev[old].to_numpy()))
            print(f"{new}: maximum score difference {error:.8g}")
            if error > 5e-4:
                raise ValueError("Replay mismatch on " + new)

    compare(
        tag + "_predictions.csv",
        {k: k for k in [*heads.SPECS, "base", "base_r", "fusion", "enhanced"]},
    )
    if full:
        compare("ff_full_check.csv", {"ff_corrected": "corrected", "ff_full": "previous_detector"})


def cli():
    if not __debug__:
        raise RuntimeError("Run without -O so input checks stay enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ["demo", "train", "score", "prepare", "order"]:
        p = sub.add_parser(mode)
        if mode != "demo":
            p.add_argument("tag", choices=banks.TAGS)
        if mode in ("train", "score"):
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--bank", type=Path, help="Portable NPZ")
            g.add_argument("--project", type=Path, help="Private experiment cache root")
        if mode in ("order", "prepare"):
            p.add_argument("--manifest", type=Path, required=True)
        if mode in ("score", "order"):
            p.add_argument("--model", type=Path, required=True)
        if mode in ("train", "prepare"):
            p.add_argument("--ff-full", action="store_true")
        if mode in ("train", "score", "prepare"):
            p.add_argument("--uniform", action="store_true")
        if mode == "train":
            p.add_argument("--gpu", action="store_true", help="Run the color ridge solver on CUDA")
            p.add_argument(
                "--compare-original",
                action="store_true",
                help="Check private reference after scoring",
            )
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    mode = args.command
    tag = "fav" if mode == "demo" else args.tag
    full = getattr(args, "ff_full", False)
    uniform = getattr(args, "uniform", False)
    if uniform and tag != "clean":
        parser.error("--uniform is for DF26")
    if full and tag != "ff":
        parser.error("--ff-full is for FF++")
    if mode in ("prepare", "order"):
        import prepare

        if mode == "prepare":
            prepare.prepare(args.manifest, tag, args.out, full, uniform)
        else:
            prepare.order(args.manifest, tag, args.model, args.out)
        return
    if mode == "score":
        meta = json.loads((args.model / "model.json").read_text())
        if meta["tag"] != tag:
            parser.error("Incorrect model tag")
        full = meta["full"]
    if mode == "demo":
        bank = demo()
    elif args.project:
        bank = banks.legacy(args.project, tag, full, uniform)
    else:
        if uniform or getattr(args, "compare_original", False):
            parser.error("Use --uniform at preparation time. Reference replay needs --project.")
        bank = banks.read(args.bank, tag, full)
    d = bank[0]
    engine.validate(d, training=mode != "score")
    if mode == "score":
        p = engine.predict(*bank, args.model)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        p.to_csv(args.out, index=False)
        return
    test = d.split.to_numpy() == "test"
    dev = banks.subset(bank, ~test)
    engine.train(tag, *dev, args.out, gpu=getattr(args, "gpu", False))
    del dev
    heldout = banks.subset(bank, test)
    del bank
    p = engine.predict(*heldout, args.out)
    engine.evaluate(p, args.out / "metrics")
    if mode == "demo":
        if not p.equals(engine.predict(*heldout, args.out)):
            raise AssertionError("Replay failed")
        print("Synthetic replay passed. Demo scores have no benchmark meaning.")
    if getattr(args, "compare_original", False):
        verify_original(p, args.project, tag, uniform, full)


if __name__ == "__main__":
    cli()
