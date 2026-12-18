import sys, os, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.hazards import Hazard, point_in_polygon, evaluate, segment_sand

SQ = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
BUNKER = np.array([[482, 379], [487, 380], [508, 379], [523, 374], [525, 372], [525, 370],
                   [490, 371], [484, 373], [483, 375], [484, 378]], float)


class TestPIP(unittest.TestCase):
    def test_inside_outside_edge(self):
        self.assertTrue(point_in_polygon((5, 5), SQ))
        self.assertFalse(point_in_polygon((15, 5), SQ))
        self.assertFalse(point_in_polygon((-0.01, 5), SQ))
        self.assertTrue(point_in_polygon((10, 5), SQ))     # on edge counts as inside
        self.assertTrue(point_in_polygon((0, 0), SQ))      # vertex
        self.assertFalse(point_in_polygon((5, 10.5), SQ))

    def test_concave(self):
        U = np.array([[0, 0], [10, 0], [10, 10], [7, 10], [7, 3], [3, 3], [3, 10], [0, 10]], float)
        self.assertFalse(point_in_polygon((5, 6), U))
        self.assertTrue(point_in_polygon((1, 6), U))


class TestBunker(unittest.TestCase):
    def setUp(self):
        self.h = [Hazard("front bunker", "bunker", BUNKER)]

    def test_real_landing_triggers(self):
        r = evaluate(self.h, (498.0, 374.6), descent_deg=45)
        self.assertTrue(r["hit"]); self.assertEqual(r["lie"], "buried lie")

    def test_shallow_is_clean(self):
        self.assertEqual(evaluate(self.h, (498.0, 374.6), descent_deg=20)["lie"], "clean lie")

    def test_outside_landings_do_not_trigger(self):
        for p in [(490.5, 340.3),   # flat-terrain 148 yd landing
                  (352.1, 377.0),   # straight (tilt 0) fit
                  (378.0, 360.0),   # legacy 2D
                  (495.0, 343.0),   # Shot Tracer endpoint
                  (530.0, 375.0), (506.5, 366.5), (506.5, 383.0)]:   # just outside the sand
            r = evaluate(self.h, p, descent_deg=45)
            self.assertFalse(r["hit"], p); self.assertIsNone(r["lie"])

    def test_centroid_inside(self):
        self.assertTrue(evaluate(self.h, (506.5, 375.0))["hit"])


class TestSegment(unittest.TestCase):
    def test_synthetic_sand(self):
        img = np.zeros((100, 100, 3), np.uint8); img[:] = (40, 160, 120)       # grass (BGR)
        cv_poly = np.array([[30, 40], [70, 40], [70, 60], [30, 60]], np.int32)
        import cv2
        cv2.fillPoly(img, [cv_poly], (225, 235, 240))                         # sand
        p = segment_sand(img, (0, 0, 100, 100))
        self.assertTrue(point_in_polygon((50, 50), p))
        self.assertFalse(point_in_polygon((10, 10), p))


if __name__ == "__main__":
    unittest.main()
