"""Regression tests for COLMAP vertical-baseline rectification, stable-zone offset,
non-rigid quadrant guard, RANSAC homography and photometric-invariant optical flow."""
import unittest

import cv2
import numpy as np

from slopevision import change, config, flow, recon_colmap, register


class UpgradeRegressionTest(unittest.TestCase):
    def test_vertical_baseline_rectification_roundtrip(self):
        w0, h0 = 640, 480
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        RA, tA = np.eye(3), np.zeros(3)
        ang = np.deg2rad(8.0)
        RB = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ang), -np.sin(ang)], [0.0, np.sin(ang), np.cos(ang)]])
        tB = -RB @ np.array([0.02, 0.25, 0.01])
        R = RB @ RA.T
        t = tB - R @ tA

        R1, R2, P1, P2, Q, rect_size, vert = recon_colmap._rectify_pair(K, K, (w0, h0), R, t, alpha=1.0)
        self.assertTrue(vert)
        self.assertEqual(rect_size, (int(round(h0 * 1.25)), int(round(w0 * 1.25))))

        rng = np.random.default_rng(42)
        Xw = np.column_stack([rng.uniform(-0.3, 0.3, 50), rng.uniform(-0.3, 0.3, 50), rng.uniform(0.8, 1.4, 50)])
        Xr1 = (Xw @ RA.T + tA) @ R1.T
        u1 = np.c_[Xr1, np.ones(len(Xw))] @ P1.T
        u2 = np.c_[Xr1, np.ones(len(Xw))] @ P2.T
        u1 = u1[:, :2] / u1[:, 2:3]
        u2 = u2[:, :2] / u2[:, 2:3]
        self.assertLess(float(np.abs(u1[:, 1] - u2[:, 1]).max()), 1e-10)

        disp = u1[:, 0] - u2[:, 0]
        hom = np.c_[u1[:, 0], u1[:, 1], disp, np.ones(len(Xw))] @ Q.T
        Xrec = hom[:, :3] / hom[:, 3:4]
        Xw_rec = ((Xrec @ R1) - tA) @ RA
        self.assertLess(float(np.linalg.norm(Xw_rec - Xw, axis=1).max()), 1e-12)

    def test_stable_zone_offset_preserves_widespread_erosion(self):
        cfg = config.make_config({"cell": 0.01})
        dem0 = np.zeros((100, 100), dtype=np.float64)
        dem1 = np.zeros((100, 100), dtype=np.float64)
        # 55% of the slope experiences uniform 10 mm sheet erosion; 45% remains stable
        dem1[:55, :] = -0.010
        stable = np.zeros((100, 100), dtype=bool)
        stable[60:, :] = True

        # Without stable mask, global median is -10 mm and erases the entire erosion!
        global_res = change.compare(dem0, dem1, cfg, stable_mask=None)
        stable_res = change.compare(dem0, dem1, cfg, stable_mask=stable)
        self.assertLess(global_res["erosion_vol_L"], 0.1)
        self.assertGreater(stable_res["erosion_vol_L"], 5.0)
        self.assertEqual(stable_res["offset_source"], "stable_zone")
        self.assertGreaterEqual(stable_res["erosion_vol_unc_L"], 0.0)

    def test_nonrigid_quadrant_guard_clamps_to_plane(self):
        cfg = config.make_config({"register_mode": "nonrigid", "drift_degree": 3})
        dem0 = np.zeros((80, 80), dtype=np.float64)
        dem1 = np.zeros((80, 80), dtype=np.float64)
        # Leave only the left half valid so two quadrants have zero stable cells
        dem1[:, 40:] = np.nan
        dem1[:, :40] = 0.002
        _, info = register.refine(dem0, dem1, cfg, [0, 0.4, 0, 0.4])
        self.assertEqual(info["degree"], 1)
        self.assertIn("degree_clamped", info)

    def test_ransac_homography_rejects_outlier_marker(self):
        markers_mm = {0: (0.0, 0.0), 1: (500.0, 0.0), 2: (500.0, 500.0), 3: (0.0, 500.0), 4: (250.0, 250.0)}
        H_true = np.array([[1.2, 0.05, 40.0], [-0.03, 1.15, 30.0], [1e-5, -2e-5, 1.0]])
        corners = {}
        for mid, (x, y) in markers_mm.items():
            p = cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), H_true)[0, 0]
            if mid == 4:
                p = p + np.array([65.0, -50.0], dtype=np.float32)  # gross glare outlier
            corners[mid] = np.array([p + [-10, -10], p + [10, -10], p + [10, 10], p + [-10, 10]], np.float32)
        H, rms, n_used = flow.board_homography(corners, markers_mm)
        self.assertIsNotNone(H)
        self.assertEqual(n_used, 4)
        self.assertLess(rms, 0.5)

    def test_photometric_znorm_invariant_to_wetting_darkening(self):
        rng = np.random.default_rng(7)
        base = cv2.GaussianBlur(rng.uniform(80, 220, (200, 200)).astype(np.float32), (5, 5), 0)
        dry = np.clip(base, 0, 255).astype(np.uint8)
        wet = np.clip(base * 0.52, 0, 255).astype(np.uint8)
        n_dry = flow.normalize_photometric(dry, mode="znorm")[20:-20, 20:-20].astype(np.float32)
        n_wet = flow.normalize_photometric(wet, mode="znorm")[20:-20, 20:-20].astype(np.float32)
        corr = float(np.corrcoef(n_dry.ravel(), n_wet.ravel())[0, 1])
        self.assertGreater(corr, 0.98)


if __name__ == "__main__":
    unittest.main()
