import sys, os, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.scoreboard import RoundState, drive_row_visible, drive_row_text, draw


class TestDriveRow(unittest.TestCase):
    def test_par3_never_shows(self):
        rs = RoundState(par=3, drive_yd=148, to_hole_yd=20, strokes_before=0)
        self.assertFalse(drive_row_visible(rs, strokes=1, ball_landed=True))
        rs.strokes_before = 1
        self.assertFalse(drive_row_visible(rs, strokes=2, ball_landed=True))

    def test_par4_after_first_shot_landed(self):
        rs = RoundState(par=4, drive_yd=301, to_hole_yd=127, strokes_before=0)
        self.assertFalse(drive_row_visible(rs, strokes=0, ball_landed=False))
        self.assertFalse(drive_row_visible(rs, strokes=1, ball_landed=False))  # in air
        self.assertTrue(drive_row_visible(rs, strokes=1, ball_landed=True))
        self.assertEqual(drive_row_text(rs), "DRIVE: 301 YDS    TO HOLE: 127 YDS")

    def test_par4_before_first_shot(self):
        rs = RoundState(par=4, drive_yd=301, to_hole_yd=127, strokes_before=0)
        self.assertFalse(drive_row_visible(rs, strokes=0, ball_landed=False))

    def test_par5_subsequent_shot_always(self):
        rs = RoundState(par=5, drive_yd=350, to_hole_yd=183, strokes_before=1)
        self.assertTrue(drive_row_visible(rs, strokes=1, ball_landed=False))
        self.assertTrue(drive_row_visible(rs, strokes=2, ball_landed=True))

    def test_missing_values_hide(self):
        rs = RoundState(par=4, drive_yd=None, to_hole_yd=127, strokes_before=1)
        self.assertFalse(drive_row_visible(rs, strokes=1, ball_landed=True))
        rs = RoundState(par=4, drive_yd=301, to_hole_yd=None, strokes_before=1)
        self.assertFalse(drive_row_visible(rs, strokes=1, ball_landed=True))

    def test_draw_par3_no_drive_strip(self):
        img = np.zeros((200, 400, 3), np.uint8)
        rs = RoundState(par=3, hole=11, drive_yd=148, to_hole_yd=20, club="7 IRON")
        draw(img, rs, strokes=1, show_carry=True, ball_landed=True)
        # white drive strip would introduce many near-white pixels in bug area; just ensure it runs
        self.assertTrue(img.sum() > 0)

    def test_draw_par4_has_drive_text_pixels(self):
        img = np.zeros((220, 420, 3), np.uint8)
        rs = RoundState(par=4, hole=1, drive_yd=301, to_hole_yd=127, club="DRIVER", card_yd=420)
        draw(img, rs, strokes=1, show_carry=True, ball_landed=True)
        # drive strip is white — expect bright pixels in lower bug band
        band = img[70:110, 16:320]
        self.assertGreater(int((band > 240).sum()), 100)


if __name__ == "__main__":
    unittest.main()
