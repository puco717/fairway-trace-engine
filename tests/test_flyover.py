import sys, os, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.flyover import (
    trigger_frame, timing, FlyoverConfig, camera_path, render, render_frame,
    FlyoverScene, preview_callouts, PAL, is_sand_pixel,
)


class TestFlyoverTiming(unittest.TestCase):
    def test_trigger_after_splash(self):
        cut = trigger_frame(371.2, 406, 422, 30.0)
        self.assertGreaterEqual(cut, 406)
        self.assertLessEqual(cut, 422)

    def test_trigger_clamps_to_clip(self):
        cut = trigger_frame(371.2, 500, 422, 30.0)
        self.assertEqual(cut, 422)

    def test_trigger_not_before_landing(self):
        cut = trigger_frame(371.2, 350, 422, 30.0)
        self.assertGreaterEqual(cut, int(371.2 + 0.5 * 30))

    def test_timing_counts(self):
        n_move, n_hold, tot = timing(FlyoverConfig(secs=9.0, hold_secs=1.75, fps=30))
        self.assertEqual(n_move, 270)
        self.assertEqual(n_hold, 52)
        self.assertEqual(tot, n_move + n_hold)

    def test_preview_camera_ends_high_short_of_green(self):
        land = np.array([-5.0, 130.0, -9.0])
        green_y = 167.67 * 0.9144
        e0, t0 = camera_path(0.0, land, mode="preview", green_y=green_y)
        e1, t1 = camera_path(1.0, land, mode="preview", green_y=green_y)
        self.assertLess(e0[1], e1[1])
        self.assertGreater(e1[2], 60.0)                 # stays high (overview)
        self.assertLess(e1[1], green_y - 50.0)
        self.assertGreater(e1[1], green_y - 75.0)

    def test_whole_hole_camera_ends_high_short_of_green(self):
        land = np.array([-5.0, 130.0, -9.0])
        green_y = 167.67 * 0.9144
        e0, t0 = camera_path(0.0, land, mode="whole_hole", green_y=green_y)
        e1, t1 = camera_path(1.0, land, mode="whole_hole", green_y=green_y)
        self.assertLess(e0[1], e1[1])
        self.assertLess(e1[2], e0[2])
        self.assertGreater(e1[2], 35.0)
        self.assertLess(e1[1], green_y - 40.0)
        self.assertGreater(e1[1], green_y - 70.0)

    def test_post_shot_camera_ends_near_landing(self):
        land = np.array([-5.0, 130.0, -9.0])
        e0, t0 = camera_path(0.0, land, mode="post_shot")
        e1, t1 = camera_path(1.0, land, mode="post_shot")
        self.assertLess(e0[1], e1[1])
        self.assertGreater(e1[1], land[1] - 30)


class _FlatTerrain:
    def __call__(self, r):
        return 0.0
    def describe(self):
        return "flat"


def _mini_hole():
    return {
        "green_center": [0.0, 167.67],
        "features": [
            {"kind": "fairway", "closed": True,
             "pts": [[-5, 40], [5, 40], [5, 150], [-5, 150]]},
            {"kind": "water", "closed": True,
             "pts": [[-20, 110], [20, 110], [20, 130], [-20, 130]]},
            {"kind": "bunker", "closed": True,
             "pts": [[-7.2, 144.3], [0.3, 144.3], [0.3, 153.3], [-7.2, 153.3]]},
            {"kind": "bunker", "closed": True,
             "pts": [[-11.8, 176.8], [-2.1, 176.8], [-2.1, 184.2], [-11.8, 184.2]]},
            {"kind": "green", "closed": True,
             "pts": [[-10, 155], [10, 155], [10, 180], [-10, 180]]},
        ],
    }


class TestPreviewNoTrace(unittest.TestCase):
    def test_preview_config_defaults_hide_shot_graphics(self):
        cfg = FlyoverConfig(mode="preview")
        self.assertEqual(cfg.mode, "preview")
        self.assertFalse(cfg.show_legend)
        self.assertFalse(cfg.show_scorebug)
        self.assertFalse(cfg.show_trace)
        self.assertFalse(cfg.show_landing)

    def test_preview_render_draws_no_trace_or_landing_label(self):
        # Ball path present in scene but preview must not draw it / landing marker.
        hd = _mini_hole()
        # Fake ball arc in world metres (will convert inside scene with rot=0)
        t = np.linspace(0, 1, 40)
        ball = np.column_stack([np.zeros_like(t), t * 140.0, 20.0 * t * (1 - t)])
        land = np.array([0.0, 140.0, 0.0])
        scene = FlyoverScene(hd, _FlatTerrain(), rot_deg=0.0, world_ball_ps=ball, landing_world=land)
        # Force a bright unique track color so we can detect if drawn
        cfg = FlyoverConfig(mode="preview", secs=0.2, hold_secs=0.1, fps=10,
                            show_trace=False, show_landing=False, show_legend=False,
                            show_yardage_callouts=False, W=320, H=180)
        # Render one mid frame directly
        eye, tgt = camera_path(0.5, scene.land_xyz, mode="preview",
                               green_y=167.67 * 0.9144)
        img, land_px, _ = render_frame(scene, eye, tgt, 320, 180,
                                       show_label=True, label_text="TEE SHOT\nIN BUNKER\n148 YDS",
                                       callouts=None, show_flag=True,
                                       show_trace=False, show_landing=False)
        self.assertIsNone(land_px)
        # No cyan track pixels (PAL track is BGR (0,215,255))
        track = PAL["track"]
        # Allow tiny accidental matches; require essentially none
        mask = (img[:, :, 0] == track[0]) & (img[:, :, 1] == track[1]) & (img[:, :, 2] == track[2])
        self.assertLess(int(mask.sum()), 5)
        # No landing-label text box content "TEE SHOT" white-on-black style: search for pure white label boxes
        # with the distinctive multi-line landing label is harder; land_px None is the main gate.
        # Also ensure render() meta reports no trace
        fres = render(scene, FlyoverConfig(mode="preview", secs=0.2, hold_secs=0.1, fps=10,
                                           W=320, H=180, show_yardage_callouts=False))
        self.assertEqual(fres.start_meta.get("ball_trace"), "none (preview)")
        self.assertFalse(fres.start_meta.get("show_trace"))
        self.assertFalse(fres.start_meta.get("show_landing"))
        self.assertFalse(fres.start_meta.get("show_legend"))

    def test_preview_callouts_are_hole_yardages(self):
        texts = [c["text"] for c in preview_callouts()]
        self.assertIn("128 YDS", texts)
        self.assertIn("144 YDS", texts)
        self.assertTrue(any("151" in t or "168" in t for t in texts))
        self.assertTrue(all("BUNKER" not in t and "TEE" not in t for t in texts))

    def test_sand_pixel_helper(self):
        self.assertTrue(is_sand_pixel((185, 225, 240)))
        self.assertTrue(is_sand_pixel((210, 235, 245)))
        self.assertFalse(is_sand_pixel((52, 108, 68)))   # rough
        self.assertFalse(is_sand_pixel((115, 210, 145)))  # green


if __name__ == "__main__":
    unittest.main()
