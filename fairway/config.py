"""Central configuration. All distances in metres, angles in degrees unless noted."""
from dataclasses import dataclass, field
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(os.path.dirname(ROOT), "test-reference")
VIDEO = os.path.join(REF_DIR, "reference-video-2026-11-04.mp4")
SHOT_TRACER_VIDEO = os.path.join(REF_DIR, "second-video-2026-11-04.mp4")
OUT_DIR = os.path.join(ROOT, "output")

YD = 0.9144
# Horseshoe Bend CC hole 11 (par 3). Only Blue is confirmed (165 yds); others are placeholders.
TEES = {"Blue": 165}
HOLE_LABEL = "Hole 11 \u00b7 Par 3 \u00b7 {yds} yds ({tee})"


@dataclass
class CameraConfig:
    hfov_deg: float = 67.4          # iPhone 15 Plus main 26 mm-equiv (Apple spec); 4:3 diag-equiv width 34.6 mm -> 2*atan(17.3/26); 16:9 video uses full sensor width; stabilization crop not modelled (unsourced)
    horizon_row: float = 330.0      # image row of the horizon -> pitch
    height_m: float = 1.5           # phone ~5 ft off the ground
    lateral_offset_m: float = 0.0   # camera's offset right(+) of target line; only defines the
                                    # azimuth reference, does not change the fitted image path
    roll_deg: float = 0.0


@dataclass
class BallConfig:
    mass: float = 0.04593
    diameter: float = 0.04267
    rho: float = 1.20
    cd: float = 0.25
    cl: float = 0.19                # constant backspin lift coefficient (mid-iron)
    tilt_deg: float = 0.0           # spin-axis tilt, + = curves right (fade for RH)
    g: float = 9.81
    dt: float = 0.01


@dataclass
class DetectorConfig:
    diff_thresh: int = 15
    min_area: int = 2
    max_area: int = 120
    max_aspect: float = 3.0         # streak gate
    big_blob_area: int = 300        # golfer / club / flare masses
    big_blob_dilate: int = 41
    ref_frames: tuple = (5, 40)     # pre-swing reference window
    ref_thresh: int = 12


@dataclass
class TrackerConfig:
    tee_search_rows: tuple = (0.55, 0.95)   # tee ball lives in lower part of frame
    first_window: int = 260                 # px above tee to search for first flight point
    gate_base: float = 22.0
    gate_per_miss: float = 14.0
    conf_decay: float = 0.85
    max_misses: int = 6
    size_drop_ratio: float = 0.5           # reject sudden blob-size / contrast collapse
    contrast_drop_ratio: float = 0.25


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    tee: str = "Blue"
    carry_yds: float = None        # measured carry override (148 yd = front bunker centre, ariad.golf)
    carry_weight_px_per_m: float = 6.0
    legacy_hang_s: float = 5.5
    legacy_landing_row: float = 360.0

    @property
    def carry_m(self):
        return (self.carry_yds or TEES[self.tee]) * YD
