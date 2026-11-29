"""Focused regressions for point/pixel association and semantic volume accounting."""
import unittest

import numpy as np

from slopevision import recon, visual_semantic


class VisualSegmentationTest(unittest.TestCase):
    def test_pointmap_labels_follow_kept_rgb_pixels(self):
        rgb = np.zeros((2, 2, 2, 3), dtype=np.uint8)
        rgb[..., 0] = [[[0, 1], [2, 3]], [[4, 3], [2, 1]]]
        keep = np.array([[[True, False], [False, True]], [[True, True], [True, False]]])
        out = recon._pointmap_labels(lambda image: image[..., 0], rgb, keep)
        np.testing.assert_array_equal(out["visual_labels"], [0, 3, 4, 3, 2])
        np.testing.assert_array_equal(out["visual_views"], [0, 0, 1, 1, 1])

    def test_grid_votes_once_per_view_and_leaves_ties_unclassified(self):
        samples = [(0, 0, 1)] * 20 + [(0, 1, 3), (0, 2, 3)]
        samples += [(1, 0, 4), (1, 1, 3), (1, 2, 255)]
        samples += [(2, 0, 1), (3, 0, 4), (3, 0, 3)]
        cells, views, labels = np.array(samples).T
        points = np.column_stack([cells + 0.5, np.full(len(cells), 0.5), np.zeros(len(cells))])
        points = np.vstack([points, [1.5, 0.5, 1.0], [-0.1, 0.5, 0.0]])
        out = visual_semantic.rasterize(points, np.r_[labels, 4, 3], np.r_[views, 3, 3],
                                        np.array([[0.0, 0.0, np.nan, 0.0]]), [0, 4, 0, 1],
                                        {"cell": 1, "z_gate": 0.1})
        np.testing.assert_array_equal(out, [[3, 255, 255, 255]])

    def test_class_volumes_partition_the_geometric_change(self):
        cmp = {"valid": np.array([[True, True, True, False]]), "diff": np.array([[-0.01, 0.02, -0.03, np.nan]]),
               "ero": np.array([[True, False, True, False]]), "dep": np.array([[False, True, False, False]])}
        report = visual_semantic.summarize(cmp, np.array([[3, 4, 255, 255]]), 0.1)
        classes = report["by_class"]
        self.assertAlmostEqual(report["classified_coverage_pct"], 200 / 3)
        self.assertAlmostEqual(classes["protection"]["erosion_L"], 0.1)
        self.assertAlmostEqual(classes["unprotected_reference"]["deposition_L"], 0.2)
        self.assertAlmostEqual(classes["unclassified"]["area_m2"], 0.01)
        self.assertAlmostEqual(sum(c["erosion_L"] for c in classes.values()), 0.4)


if __name__ == "__main__":
    unittest.main()
