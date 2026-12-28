"""Phone-photo regressions. No weights, GPU or external data needed."""
import base64
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from slopevision import photos, recon, recon_colmap


class PhoneInputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "手机照片"
        self.root.mkdir()

    def photo(self, name, orientation=1):
        # Off-centre ArUco close to the edge that a square crop would discard.
        arr = np.full((320, 480), 240, dtype=np.uint8)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        arr[80:160, 25:105] = cv2.aruco.generateImageMarker(d, 7, 80)
        exif = Image.Exif()
        exif[274] = orientation
        exif[272] = "phone"
        path = self.root / name
        Image.fromarray(arr).convert("RGB").save(path, exif=exif, quality=98)
        return path

    def test_orientation_matches_marker_and_thumbnail_without_writes(self):
        path = self.photo("竖拍.JpEg", 6)
        original = path.read_bytes()
        self.photo("._竖拍.JPEG")
        (self.root / "folder.png").mkdir()
        self.assertEqual(recon.list_images(self.root), [str(path)])
        markers, size = recon.detect_markers_fullres(path)
        self.assertEqual(size, (320, 480))
        np.testing.assert_allclose(markers[7], [199.5, 64.5], atol=0.15)
        thumb = base64.b64decode(recon.make_thumb_b64(path).split(",")[1])
        with Image.open(io.BytesIO(thumb)) as image:
            self.assertEqual(image.size, (67, 100))
        self.assertEqual(path.read_bytes(), original)

    def test_vggt_padding_and_texture_roundtrip(self):
        files = [self.photo("a.PnG"), self.photo("b.Jpg", 8)]
        batch, valid, _ = recon._vggt_batch(files)
        self.assertEqual(batch.shape, (2, 518, 518, 3))
        self.assertTrue(np.all(batch[~valid] == 255))
        np.testing.assert_array_equal(valid.sum((1, 2)), [350 * 518] * 2)
        for i, path in enumerate(files):
            width, height = photos.read_rgb(path).size
            y, x = np.nonzero(valid[i])
            corners = np.array([[-0.5, -0.5], [width - 0.5, height - 0.5]])
            args = (width, height, batch.shape[1:3], (448, 448))
            u, v = recon.vggt_input_xy(*corners.T, *args)
            np.testing.assert_allclose(u + 0.5, np.array([x.min(), x.max()+1]) * 448 / 518)
            np.testing.assert_allclose(v + 0.5, np.array([y.min(), y.max()+1]) * 448 / 518)
            np.testing.assert_allclose(recon.vggt_original_xy(u, v, *args), corners.T)

    def test_marker_lands_on_the_correct_pixel_after_padding_and_downscale(self):
        files = [self.photo("a.Jpg"), self.photo("b.png", 6)]
        # Synthetic point maps encode their image coordinates as XYZ values.
        y, x = np.mgrid[:448, :448]
        xyz = np.stack((x, y, np.zeros_like(x)), axis=-1).astype(np.float32)
        mp = np.stack([xyz, xyz])
        centers, counts = recon.marker_centres_fullres(files, mp, np.ones(mp.shape[:-1]), (518, 518))
        expected = (np.array([65 * 518 / 480, 84 + 120 * 350 / 320]) +
                    np.array([84 + 200 * 350 / 320, 65 * 518 / 480])) * (0.5 * 448 / 518) - 0.5
        self.assertEqual(counts[7], 2)
        np.testing.assert_allclose(centers[7][:2], expected, atol=0.15)

    def test_colmap_groups_upright_dimensions_preserving_names_and_originals(self):
        files = [self.photo(f"{i}.JPG") for i in range(3)]
        cache = self.root.parent / "cache"
        folder, names, mixed = recon_colmap._colmap_inputs(self.root, cache)
        self.assertEqual(folder, self.root)
        self.assertFalse(mixed or cache.exists())
        rotated = self.photo("竖拍.jpg", 6)
        before = rotated.read_bytes()
        folder, names, mixed = recon_colmap._colmap_inputs(self.root, cache)
        self.assertTrue(mixed)
        self.assertCountEqual(names, [f"480x320/{p.name}" for p in files] + ["320x480/竖拍.jpg"])
        with Image.open(Path(folder) / "320x480/竖拍.jpg") as image:
            self.assertEqual(image.size, (320, 480))
            self.assertEqual(image.getexif().get(274, 1), 1)
            self.assertEqual(image.getexif()[272], "phone")
        self.assertEqual(rotated.read_bytes(), before)

    def test_long_edge_cap_and_token_budget(self):
        self.assertEqual(recon._vggt_output_hw((350, 518), 518, 12, True), (350, 518))
        self.assertEqual(recon._vggt_output_hw((518, 350), 392, 12, True), (392, 266))
        self.assertEqual(recon._vggt_output_hw((518, 518), 518, 12, True), (448, 448))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("vggt"),
                         "optional VGGT backend unavailable")
    def test_vggt_ignores_padding_before_confidence_filter(self):
        import torch
        for i, size in enumerate(((240, 480), (480, 240), (480, 240))):
            Image.new("RGB", size, (60, 20, 30)).save(self.root / f"{i}.png")

        def predict(images):
            # Make the padding more confident than actual pixels.
            return {"world_points": images.permute(0, 2, 3, 1)[None].clone(),
                    "world_points_conf": torch.where(images[:, 0] > 0.99, 100., 1.)[None]}

        with patch.object(recon, "_get_model", return_value=predict):
            out = recon.reconstruct_vggt(self.root, device="cpu", max_width=196, conf_pct=75,
                                        return_views=True)
        views = out["views"]
        self.assertEqual(views["in_hw"], (518, 518))
        self.assertEqual(views["valid"].shape, (3, 196, 196))
        self.assertGreater(len(out["points"]), 0)
        self.assertTrue(np.all(out["conf"] == 1.))
        self.assertTrue(np.all(out["colors"][:, 0] <= 61))
        np.testing.assert_array_equal(out["points"], views["xyz"][views["valid"]])


if __name__ == "__main__":
    unittest.main()
