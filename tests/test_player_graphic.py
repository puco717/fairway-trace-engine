import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.player_graphic import draw, fmt_handicap


class TestPlayerGraphic(unittest.TestCase):
    def test_fmt(self):
        self.assertEqual(fmt_handicap(12), "HCP 12")
        self.assertEqual(fmt_handicap(12.5), "HCP 12.5")
        self.assertIsNone(fmt_handicap(None))

    def test_draw_pixels(self):
        img = np.zeros((120, 400, 3), np.uint8)
        box = draw(img, "Jordan", handicap=12, player_num=1)
        self.assertIsNotNone(box)
        self.assertGreater(int(img.sum()), 0)

    def test_empty_name_draws_nothing(self):
        img = np.zeros((80, 200, 3), np.uint8)
        self.assertIsNone(draw(img, ""))
        self.assertEqual(int(img.sum()), 0)


if __name__ == "__main__":
    unittest.main()
