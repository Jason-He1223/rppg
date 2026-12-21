"""Fast data-free regression checks. Run with python -m unittest."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import banks
import engine
import heads
import prepare
import regional
import rgb
import run
from extract import select


class Tests(unittest.TestCase):
    def test_temporal(self):
        self.assertEqual(select("ff", 300), [70])
        self.assertEqual(select("clean", 251), [0, 80, 91])
        self.assertEqual(select("fav", 90), [0])
        self.assertEqual(select("cdf", 180), [0])
        with self.assertRaises(ValueError):
            select("cdf", 159)
        a = np.random.default_rng(12).integers(0, 256, size=(160, 96, 96, 3), dtype=np.uint8)
        native = rgb.transform(a)["native"]
        full = rgb.describe(a.astype("float32"))
        for k in heads.C:
            np.testing.assert_allclose(native[k], full[k])
        self.assertEqual(rgb.uniform_window(a[:81], 0).shape, (160, 64, 3))

    def test_split_protection(self):
        d, *_ = run.demo()
        engine.validate(d)
        d.loc[0, "group"] = d.iloc[-1].group
        with self.assertRaises(ValueError):
            engine.validate(d)

    def test_one_ff_window(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r = np.random.default_rng(71)
            latent = r.normal(size=(64, 160, 8, 8)).astype("float32")
            signal, _ = regional.describe(latent)
            arrays = dict(
                latent=latent,
                wave=signal,
                crop=r.integers(0, 256, size=(160, 96, 96, 3), dtype=np.uint8),
            )
            for k in ["lip", "resface", "dino", "small", "face"]:
                arrays[k] = r.normal(size=(160, 512 if k in ["lip", "resface"] else 384)).astype(
                    "float16"
                )
            row = {}
            for k, a in arrays.items():
                path = root / (k + ".npy")
                np.save(path, a)
                row[k + "_path"] = path
            import pandas as pd

            p = root / "windows.csv"
            pd.DataFrame([dict(video_id="one", **row)]).to_csv(p, index=False)
            prepare.prepare(p, "ff", root / "bank.npz", True)
            d, x, m, f = banks.read(root / "bank.npz", "ff", True)
            self.assertEqual(len(d), 1)
            self.assertEqual(m["rgb"].shape[1], 2496)
            self.assertNotEqual(x["motion"].shape, f["motion"].shape)
            np.save(row["wave_path"], signal + 1)
            with self.assertRaises(ValueError):
                prepare.window(row, "ff", False, False)

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            d, x, cm, _ = run.demo()
            out = Path(td) / "run"
            dev = banks.subset((d, x, cm, None), d.split != "test")
            test = banks.subset((d, x, cm, None), d.split == "test")
            engine.train("fav", *dev, out)
            p = engine.predict(*test, out)
            self.assertTrue(p.equals(engine.predict(*test, out)))
            np.testing.assert_array_equal(p.video_id, d[d.split == "test"].video_id)
            self.assertIn("fusion", p)


if __name__ == "__main__":
    unittest.main()
