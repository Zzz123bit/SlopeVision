"""Regression checks for display-only sampling and point attribute packing."""
import base64
import unittest

import numpy as np

from slopevision.viewer3d import _surface_sample, _voxel_sample, pack_scene, sample_point_dz_mm


class ViewerTests(unittest.TestCase):
    def test_voxel_sampling_preserves_vertical_cliff_and_measured_xyz(self):
        rng = np.random.default_rng(7)
        # Flat bench (15k pts) + vertical 20m cliff wall (5k pts at x=50)
        bench = np.column_stack([rng.uniform(0, 100, 15000), rng.uniform(0, 100, 15000), np.zeros(15000)])
        wall = np.column_stack([np.full(5000, 50.0), rng.uniform(20, 80, 5000), rng.uniform(0, 20, 5000)])
        pts = np.vstack([bench, wall]).astype(np.float32)
        orig = pts.copy()
        idx = _voxel_sample(pts, 1200, 42)
        self.assertEqual(len(np.unique(idx)), 1200)
        np.testing.assert_array_equal(pts, orig)
        # Cliff wall occupies ~12% of total surface area; ensure well represented vertically
        kept_wall = pts[idx][pts[idx][:, 2] > 1.0]
        self.assertGreater(len(kept_wall), 80)
        self.assertGreater(np.ptp(kept_wall[:, 2]), 16.0)

    def test_sampling_preserves_sparse_cells_and_original_points(self):
        rng = np.random.default_rng(26)
        xy = rng.random((20000, 2))
        xy[:18000] *= .2
        pts = np.column_stack([xy, np.zeros(len(xy))])
        orig = pts.copy()
        idx = _surface_sample(pts, 400, 42)
        np.testing.assert_array_equal(idx, _surface_sample(pts, 400, 42))
        self.assertEqual(len(np.unique(idx)), 400)
        self.assertGreater(np.count_nonzero(np.histogram2d(*xy[idx].T, bins=20,
                           range=[[0, 1], [0, 1]])[0]), 360)
        np.testing.assert_array_equal(pts, orig)

    def test_roi_and_missing_values_do_not_become_zero(self):
        pts = np.array([[0, 0, 0], [1, .5, 0], [1.5, .5, 0], [2, 1, 0], [1, 1, 0]])
        z = np.array([[0., .002], [np.nan, -.003]])
        dz = sample_point_dz_mm(pts, z, (0, 2, 0, 2), 1)
        np.testing.assert_allclose(dz, [0, 1, 2, np.nan, np.nan])
        scene = pack_scene("a", "a", pts, dz_mm=dz)
        self.assertTrue(scene["hasDz"])
        self.assertEqual(list(base64.b64decode(scene["dzB64"])), [128, 134, 140, 0, 0])

    def test_gate_and_confidence_stay_aligned(self):
        pts = np.array([[0,0,0], [1,1,.2], [2,2,-.02], [3,3,.02]])
        rgb = np.arange(12, dtype=np.uint8).reshape(4,3)
        scene = pack_scene("s", "s", pts, rgb, [1,2,1,3], z_gate=.1)
        rgba = np.frombuffer(base64.b64decode(scene["rgbaB64"]), np.uint8).reshape(-1,4)
        np.testing.assert_array_equal(rgba[:,:3], rgb[[0,2,3]])
        self.assertEqual(rgba[0,3], rgba[1,3])
        self.assertLess(rgba[1,3], rgba[2,3])
        self.assertFalse(pack_scene("s", "s", pts, conf=np.ones(4))["hasConf"])
        with self.assertRaises(ValueError):
            pack_scene("empty", "empty", pts[1:2], z_gate=.1)


if __name__ == "__main__":
    unittest.main()
