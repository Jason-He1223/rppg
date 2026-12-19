"""Run from this directory with python -m unittest -v."""
import csv
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import align


class AlignmentTests(unittest.TestCase):
    def test_tail_window(self):
        with self.assertRaises(ValueError):
            align.window_starts(59)
        for n, starts in [(60, [0]), (159, [0]), (160, [0]), (161, [0, 1]),
                          (240, [0, 80]), (241, [0, 80, 81]),
                          (328, [0, 80, 160, 168])]:
            self.assertEqual(align.window_starts(n), starts)

    def test_short_window(self):
        idx = align.source_indices(100, 0)
        self.assertEqual((len(idx), idx[0], idx[-1]), (160, 0, 99))
        np.testing.assert_array_equal(np.unique(idx), np.arange(100))
        np.testing.assert_array_equal(align.source_indices(241, 81), np.arange(81, 241))

    def test_border_clip_and_truncation(self):
        bb = SimpleNamespace(origin_x=2, origin_y=10, width=19, height=15)
        self.assertEqual(align.expanded_box(bb, 80, 30), (0, 3, 25, 30))

    def test_first_hit_highest_score(self):
        low = SimpleNamespace(categories=[SimpleNamespace(score=0.51)],
                              bounding_box=SimpleNamespace(origin_x=0, origin_y=0, width=50, height=50))
        high = SimpleNamespace(categories=[SimpleNamespace(score=0.8)],
                               bounding_box=SimpleNamespace(origin_x=15, origin_y=15, width=20, height=20))
        results = iter([[], [low, high]])
        det = SimpleNamespace(detect=lambda image: SimpleNamespace(detections=next(results)))
        mp = SimpleNamespace(Image=lambda **kwargs: None, ImageFormat=SimpleNamespace(SRGB=1))
        with patch.dict('sys.modules', mediapipe=mp):
            frames = [np.zeros((60, 60, 3), np.uint8)] * 40
            self.assertEqual(align.first_face(det, frames, np.arange(5, 40)), (6, (10, 10, 40, 40)))
            results = iter([[]] * 30 + [[high]])
            with self.assertRaises(ValueError):
                align.first_face(det, frames, np.arange(40))

    def test_export_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.mp4'
            path.write_bytes(b'test video stub')
            frames = [np.full((12, 12, 3), i, dtype=np.uint8) for i in range(75)]
            args = SimpleNamespace(video=path, out=Path(tmp) / 'out')
            with patch.object(align, 'decode', return_value=(frames, 24.0)), \
                 patch.object(align, 'first_face', return_value=(0, (0, 0, 12, 12))), \
                 patch('sys.stdout', new=io.StringIO()):
                align.export(args, detector=object())
                with (args.out / 'sample.csv').open() as f:
                    rows = list(csv.DictReader(f))
                meta, native, idx = next(align.windows(path, rows=rows))
                self.assertEqual(meta['end_sec'], 75 / 24)
                self.assertEqual(native.shape, (75, 128, 128, 3))
                np.testing.assert_array_equal(native[idx, 0, 0, 0], idx)
                with np.load(args.out / 'sample_w000.npz') as arrays:
                    np.testing.assert_array_equal(arrays['rgb_native'], native)
                    np.testing.assert_array_equal(arrays['source_frames'], idx)
                rows[0]['fps'] = '25'
                with self.assertRaisesRegex(ValueError, 'fps'):
                    next(align.windows(path, rows=rows))
                path.write_bytes(b'different file')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    next(align.windows(path, rows=rows))


if __name__ == "__main__":
    unittest.main()
