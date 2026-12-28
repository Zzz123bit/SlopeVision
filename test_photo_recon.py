"""Small CPU checks for the local photo workflow and display-only terrain."""
import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from slopevision import api, change, recon, service, surface, viewer3d


def jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), "#5D4636").save(buf, "JPEG")
    return buf.getvalue()


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        redirect = patch.object(service, "WORK", self.work.name)
        redirect.start()
        self.addCleanup(redirect.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_reject_bad_uploads_and_remove_staging(self):
        file = ("files", ("view.JPG", jpeg(), "image/jpeg"))
        with patch.object(service, "quick_recon_job") as start:
            for files in ([file]*2, [file]*25, [file]*2+[("files", ("bad.jpg", b"invalid"))],
                          [file]*2+[("files", ("phone.heic", jpeg()))]):
                res = self.client.post("/api/recon/photos", files=files)
                self.assertEqual(res.status_code, 400)
            start.assert_not_called()
        self.assertFalse(list(Path(self.work.name).iterdir()))

    def test_upload_order_relative_scale_and_cleanup(self):
        def simulate(folder, backend, **kwargs):
            self.assertEqual(backend, "vggt")
            self.assertEqual(sorted(f.name for f in Path(folder).iterdir()),
                             [f"view_{i:02}.jpg" for i in range(1, 4)])
            self.assertTrue(kwargs["return_views"])
            return dict(points=np.eye(3), colors=np.eye(3, dtype=np.uint8), cameras=[], n_images=3,
                        peak_gb=5.0)

        def immediate(job, worker):
            job["result"] = worker(job["log"].append)
            job["status"] = "done"

        files = [("files", ("../duplicate.JPG", jpeg(), "image/jpeg"))]*3
        with patch.object(service, "start_job", immediate), patch.object(recon, "reconstruct", simulate):
            res = self.client.post("/api/recon/photos", files=files)
        self.assertEqual(res.status_code, 200)
        job = service.JOBS.pop(res.json()["id"])
        self.assertFalse(job["result"]["metric_units"])
        self.assertFalse(list(Path(self.work.name).glob("upload-*")))
        html = (Path(job["out_dir"]) / "viewer3d.html").read_text(encoding="utf-8")
        self.assertIn("相对尺度", html)
        for s in ("显存", "GeForce", "RTX ", "fps-badge"):
            self.assertNotIn(s, html)


class TerrainTests(unittest.TestCase):
    def test_grid_does_not_connect_across_void_or_jump(self):
        h = np.zeros((12, 16), np.float32)
        h[:, 13:] = 18
        mask = np.ones(h.shape, bool)
        mask[3:8, 4:8] = False
        keep = surface._connected_surface(h, mask, True)
        self.assertTrue(keep[5, 2])
        self.assertFalse(keep[6, 7])
        self.assertFalse(keep[:, 13:].any())

    def test_texture_maps_preserve_points_and_mask(self):
        y, x = np.mgrid[:56,:84]
        points = np.stack((x, y, .05*x), axis=2).astype(np.float32)
        valid = np.ones((1,56,84), bool)
        valid[:,16:40,30:50] = False
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "source.jpg"
            photo.write_bytes(jpeg())
            views = dict(valid=valid, conf=valid.astype(np.float32), files=[photo], in_hw=(350,518))
            pts = points[valid[0]]
            before = pts.copy()
            mesh = surface.build_surface(views, pts, bounds=[0,83,0,55], resolution=84)
            np.testing.assert_array_equal(pts, before)
            codes = np.frombuffer(base64.b64decode(mesh["heightB64"]), "<u2").reshape(56,84)
            self.assertEqual(codes[25,35], 0)
            self.assertGreater(codes[10,10], 0)
            self.assertTrue(mesh["texture"].startswith("data:image/jpeg"))
            scene = viewer3d.pack_scene("test", "phone", pts, max_points=100)
            scene["surface"] = mesh
            self.assertIn("gl.drawElements(gl.TRIANGLES", viewer3d.render_viewer_html([scene]))

    def test_single_view_targets_are_not_independent_validation(self):
        pts = [[.02,.03,0], [.04,.39,0], [.32,.30,.02], [.12,.15,0]]
        layout = {str(i): p for i,p in enumerate(pts)}
        groups = [(np.array(p), [p], set(range(n))) for p,n in zip(pts,(3,2,1,1))]
        markers, votes = recon._match_pointmap_targets(groups, layout, [[.2,.3,.5]])
        self.assertEqual(len(markers), 4)
        evidence = {"n_markers":4,"repeated_markers":sum(n > 1 for n in votes.values())}
        result = change.assess_confidence({"thr_mm":3, "common_coverage_pct":100},
                                          evidence, evidence, None, {})
        self.assertEqual(result["level"], "LOW")


if __name__ == "__main__":
    unittest.main()

