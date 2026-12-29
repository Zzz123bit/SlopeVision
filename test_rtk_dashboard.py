"""Regression checks for the bundled DCCRP observations and offline replay."""
import base64
import io
import json
import math
import re
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from scripts.export_rtk_board import standalone
from slopevision.api import app


class RtkDashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.data = cls.client.get("/assets/live_dccrp.json").json()
        cls.epochs = cls.data["epochs"]

    def test_real_and_synthetic_replays_are_isolated(self):
        for path in ("/live", "/live?afk=1", "/live?src=dccrp&t=68.2"):
            page = self.client.get(path).text
            self.assertIn("/assets/rtk.js", page)
            self.assertNotIn("live_flow.json", page)
        self.assertIn("live_flow.json", self.client.get("/live?src=flow").text)
        self.assertEqual(self.client.get("/api/benchmarks/dccrp").json()["motion_experiment"],
                         self.data["motion_experiment"])

    def test_photos_and_ground_truth(self):
        self.assertEqual(len(self.epochs), 6)
        self.assertEqual([e["epoch"] for e in self.epochs], list(range(1, 7)))
        self.assertEqual(len({e["view"] for e in self.epochs}), 6)
        base = {m["id"]: m["rtk"] for m in self.epochs[0]["markers"]}
        errors, distances = [], []
        for i, e in enumerate(self.epochs):
            self.assertEqual(e["photo"].split("-")[1][:14], re.sub(r"\D", "", e["captured"]))
            if i:
                self.assertGreater(e["t"], self.epochs[i-1]["t"])
            with Image.open(io.BytesIO(base64.b64decode(e["view"].split(",")[1]))) as frame:
                self.assertGreaterEqual(frame.width, 1280)
                frame.verify()
            self.assertEqual(set(map(int, e["uv"])), set(range(1, 15)))
            self.assertTrue(all(0 < v < 1 for uv in e["uv"].values() for v in uv))
            self.assertEqual(sorted(m["id"] for m in e["markers"]), list(range(1, 14)))
            for m in e["markers"]:
                # Published coordinates are rounded to millimetres.
                self.assertAlmostEqual(m["disp_rtk_cm"], math.dist(m["rtk"], base[m["id"]])*100, delta=.18)
                if i:
                    errors.append(m["pos_err_cm"])
                    distances.append(abs(m["disp_rtk_cm"] - m["disp_ba_cm"]))
        self.assertEqual(len(errors), 65)
        ba = self.data["motion_experiment"]["epoch1_to_65_heldout"]["stereo_ba"]
        self.assertAlmostEqual(sum(errors)/65, ba["pos3d"]["mae_cm"], delta=.01)
        self.assertAlmostEqual(sum(distances)/65, ba["mag_mae_cm"], delta=.01)
        peak = max(self.epochs[4]["markers"], key=lambda m: m["disp_rtk_cm"])
        self.assertEqual((self.epochs[4]["t"], peak["id"], peak["disp_rtk_cm"]), (68.2, 12, 58.56))

    def test_offline_bundle(self):
        page = standalone()
        self.assertNotIn('<script src=', page)
        self.assertNotIn('href="/assets/', page)
        self.assertNotIn('class="online"', page)
        contents = page.split('id="rtk-data">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(contents), self.data)
        self.assertIn("plotly.js", page)


if __name__ == "__main__":
    unittest.main()
