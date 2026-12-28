"""Regression tests for COLMAP vertical-baseline rectification, stable-zone offset,
non-rigid quadrant guard, RANSAC homography and photometric-invariant optical flow."""
import unittest

import cv2
import numpy as np

from slopevision import align, change, config, dem, flow, recon, recon_colmap, register, stereo, viewer3d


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

    def test_fb_consistency_rejects_foreground_occlusion(self):
        rng = np.random.default_rng(11)
        ref = cv2.GaussianBlur(rng.uniform(40, 210, (180, 180)).astype(np.float32), (3, 3), 0).astype(np.uint8)
        cur = ref.copy()
        cv2.circle(cur, (90, 90), 22, 15, -1)  # sudden opaque occluder
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _, valid = flow.calc_flow_fb(dis, ref, cur, fb_max_px=1.5, min_grad=5.0)
        yy, xx = np.mgrid[0:180, 0:180]
        inside = (xx - 90) ** 2 + (yy - 90) ** 2 <= 16 ** 2
        outside = (xx - 90) ** 2 + (yy - 90) ** 2 >= 40 ** 2
        self.assertLess(float(valid[inside].mean()), 0.25)
        self.assertGreater(float(valid[outside].mean()), 0.85)

    def test_fb_holes_preserve_moving_region_and_confidence(self):
        field = np.zeros((100, 100, 2), np.float32)
        field[35:65, 40:60] = (-12, 16)
        valid = np.ones(field.shape[:2], bool)
        valid[40:60, 46:54] = False
        original = valid.copy()
        field[~valid] = (200, -300)
        filled = flow._complete_flow(field, valid)
        np.testing.assert_array_equal(valid, original)
        np.testing.assert_array_equal(filled[valid], field[valid])
        np.testing.assert_allclose(filled[50, 50], (-12, 16))
        self.assertEqual(np.percentile(np.linalg.norm(field[valid], axis=1), 95), 0)
        self.assertGreater(np.percentile(np.linalg.norm(filled, axis=2), 95), 15)

    def test_fb_completion_does_not_propagate_across_large_occlusions(self):
        field = np.full((48, 48, 2), 10, np.float32)
        valid = np.ones(field.shape[:2], bool)
        valid[8:40, 8:40] = False
        valid[24, 24] = True
        filled = flow._complete_flow(field, valid)
        np.testing.assert_array_equal(filled[24, 23], [0, 0])
        np.testing.assert_array_equal(flow._complete_flow(field, ~np.ones_like(valid)), 0)
        np.testing.assert_array_equal(flow._complete_flow(field, np.ones_like(valid)), field)

    def test_monocular_terrain_projector_and_stereo_epipolar_ba(self):
        rng = np.random.default_rng(21)
        # 16 reference control points spanning a curved natural slope + 12 interior test points
        gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 4), np.linspace(-2.4, 2.4, 4))
        xs_ref, ys_ref = gx.ravel(), gy.ravel()
        xs_te = rng.uniform(-1.2, 1.2, 12)
        ys_te = rng.uniform(-2.0, 2.0, 12)
        xs = np.concatenate([xs_ref, xs_te])
        ys = np.concatenate([ys_ref, ys_te])
        zs = 0.65 * ys + 0.25 * (1.0 - (xs / 1.5) ** 2 - 0.4 * (ys / 2.4) ** 2)
        Xw = np.column_stack([xs, ys, zs])
        K = np.array([[1800.0, 0.0, 1920.0], [0.0, 1800.0, 1080.0], [0.0, 0.0, 1.0]])

        def look_at(C, target):
            z = target - C
            z /= np.linalg.norm(z)
            x = np.cross(z, np.array([0.0, 0.0, 1.0]))
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = np.vstack([x, y, z])
            return K @ np.hstack([R, (-R @ C).reshape(3, 1)])

        PL_gt = look_at(np.array([-0.28, -5.8, 1.2]), np.array([0.0, 0.0, 0.0]))
        PR_gt = look_at(np.array([0.27, -5.8, 1.2]), np.array([0.0, 0.0, 0.0]))
        uvL = stereo.project_points(PL_gt, Xw)
        uvR = stereo.project_points(PR_gt, Xw)

        c = Xw[:16].mean(axis=0)
        n = np.linalg.svd(Xw[:16] - c, full_matrices=False)[2][2]
        frame = dem.build_frame(c, n)
        loc = dem.to_slope(Xw, frame)
        H_flat, _ = cv2.findHomography(uvL[:16], loc[:16, :2], 0)
        xy_flat = cv2.perspectiveTransform(uvL[16:].reshape(-1, 1, 2), H_flat).reshape(-1, 2)
        err_flat = float(np.linalg.norm(xy_flat - loc[16:, :2], axis=1).mean())

        proj_dem = stereo.MonocularTerrainProjector(Xw[:16], uvL[:16], frame=frame, smoothing=1e-4)
        loc_dem = proj_dem.project_to_slope(uvL[16:])
        err_dem = float(np.linalg.norm(loc_dem[:, :2] - loc[16:, :2], axis=1).mean())
        self.assertLess(err_dem, err_flat * 0.35)

        Xbg = np.column_stack([rng.uniform(-2.0, 2.0, 80), rng.uniform(-3.0, 3.0, 80), rng.uniform(-1.0, 1.5, 80)])
        sL = stereo.project_points(PL_gt, Xbg)
        sR = stereo.project_points(PR_gt, Xbg)
        cal = stereo.calibrate_stereo_epipolar(Xw[:16], uvL[:16], uvR[:16], sift_left=sL, sift_right=sR)
        Xrec, epi = stereo.triangulate_stereo(cal["PL"], cal["PR"], uvL[16:], uvR[16:])
        self.assertLess(float(np.linalg.norm(Xrec - Xw[16:], axis=1).mean()), 0.005)
        self.assertLess(float(epi.max()), 0.5)

    def test_viewer3d_camera_transform_pack_and_html(self):
        rng = np.random.default_rng(99)
        pts = np.column_stack([rng.uniform(-0.4, 0.4, 400), rng.uniform(-0.4, 0.4, 400), rng.uniform(-0.02, 0.02, 400)])
        cols = rng.integers(30, 230, (400, 3), dtype=np.uint8)
        conf = rng.uniform(0.2, 1.0, 400)
        cams = [{
            "name": "00.jpg",
            "pos": [0.0, -0.8, 0.9],
            "right": [1.0, 0.0, 0.0],
            "down": [0.0, -0.6, -0.8],
            "forward": [0.0, 0.8, -0.6],
            "thumb": "",
        }]

        # Similarity transform on camera pose preserves orthonormality and moves position accurately
        ang = np.deg2rad(35.0)
        R = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
        t = np.array([0.2, -0.1, 0.5])
        s = 1.5
        cams_t = align.transform_cameras(cams, s, R, t)
        expected_pos = s * (R @ np.array(cams[0]["pos"])) + t
        self.assertLess(float(np.linalg.norm(np.array(cams_t[0]["pos"]) - expected_pos)), 1e-9)
        self.assertAlmostEqual(float(np.dot(cams_t[0]["right"], cams_t[0]["down"])), 0.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(cams_t[0]["forward"])), 1.0, places=6)

        # Free upright alignment keeps point cloud finite and camera oriented upright
        pts_u, cams_u = viewer3d.align_free_scene_upright(pts, cams_t)
        self.assertEqual(pts_u.shape, pts.shape)
        self.assertEqual(len(cams_u), 1)
        self.assertLess(cams_u[0]["down"][2], 0.0)

        dz_mm = rng.uniform(-15.0, 8.0, 400)
        scene = viewer3d.pack_scene(
            "t1", "T1 Test", pts, rgb=cols, conf=conf, dz_mm=dz_mm, cameras=cams_t,
            markers=[{"id": "0", "pos": [-0.45, -0.45, 0.0]}, {"id": "1", "pos": [0.45, 0.45, 0.0]}],
            roi_box=[-0.4, 0.4, -0.4, 0.4], max_points=250,
            metrics=[{"k": "冲刷体积", "v": "0.14 L"}],
        )
        self.assertEqual(scene["count"], 250)
        self.assertTrue(scene["hasDz"])
        self.assertEqual(len(scene["cameras"]), 1)
        self.assertEqual(len(scene["markers"]), 2)

        html = viewer3d.render_viewer_html([scene], title="UnitTest 3D", server_mode=True)
        self.assertIn("webgl2", html)
        self.assertIn("uZScale", html)
        self.assertIn("aDz", html)
        self.assertIn("T1 Test", html)
        self.assertIn("/api/recon/quick", html)

    def test_circular_target_detector_and_unlabeled_matching(self):
        import os, tempfile
        # Render a synthetic Metashape-style circular coded target (dark dot + bright gap + segmented ring)
        img = np.full((320, 320, 3), 235, dtype=np.uint8)
        ctr = (160, 160)
        cv2.circle(img, ctr, 24, (20, 20, 20), -1)
        for deg in range(0, 360, 60):
            cv2.ellipse(img, ctr, (60, 60), 0, deg, deg + 30, (25, 25, 25), 14)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        try:
            cv2.imwrite(tmp_path, img)
            blobs = recon.detect_circular_blobs(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        self.assertEqual(len(blobs), 1)
        self.assertLess(float(np.hypot(blobs[0][0] - 160.0, blobs[0][1] - 160.0)), 1.5)

        # Verify scale-invariant 3D layout matching recovers physical IDs despite an extra decoy point
        layout = {
            "1": [0.067, 0.483, 0.0],
            "2": [0.042, 0.614, 0.0],
            "3": [0.065, 0.780, 0.0],
            "4": [0.424, 0.640, 0.0],
            "5": [0.311, 0.759, 0.044],
            "6": [0.214, 0.479, 0.020],
        }
        ang = np.deg2rad(52.0)
        R = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
        s_true, t_true = 18.5, np.array([-3.0, 2.5, 6.0])
        ids = ["1", "2", "4", "5", "6"]
        pts_sfm = np.vstack([
            align.apply_sim(np.array([layout[k] for k in ids]), s_true, R, t_true),
            np.array([[1.2, 4.4, 7.1]]),  # decoy rail bolt
        ])
        cams_sfm = align.apply_sim(np.array([[0.2, 0.6, 0.45], [0.3, 0.5, 0.50]]), s_true, R, t_true)
        mk, vw = recon.match_unlabeled_targets(pts_sfm, layout, weights=[6, 5, 7, 4, 9, 3], cam_centers=cams_sfm)
        self.assertEqual(set(mk.keys()), set(ids))
        for k in ids:
            self.assertEqual(vw[k], [6, 5, 7, 4, 9][ids.index(k)])


if __name__ == "__main__":
    unittest.main()
