"""Pinhole camera on a flat ground plane.

World frame (metres): origin at the tee ball on the ground, Z up, Y = camera's horizontal
forward direction, X = camera right. The target line direction is derived separately
from the assumed lateral offset (it only changes what we *call* azimuth 0).
"""
import math
import numpy as np


class PinholeCamera:
    def __init__(self, W, H, hfov_deg, horizon_row, height_m, tee_px, lateral_offset_m=0.0, roll_deg=0.0):
        self.W, self.H = W, H
        self.cx, self.cy = W / 2.0, H / 2.0
        self.f = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        self.pitch = math.atan2(self.cy - horizon_row, self.f)   # + = looking down
        sp, cp = math.sin(self.pitch), math.cos(self.pitch)
        self.fwd = np.array([0.0, cp, -sp])
        self.right = np.array([1.0, 0.0, 0.0])
        self.down = np.cross(self.fwd, self.right)
        # roll about the optical axis (+ = camera rotated clockwise as seen from behind,
        # i.e. world verticals lean with their tops to the LEFT in the image)
        self.roll = math.radians(roll_deg)
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        r0, d0 = self.right.copy(), self.down.copy()
        self.right, self.down = cr * r0 + sr * d0, -sr * r0 + cr * d0
        self.R = np.stack([self.right, self.down, self.fwd])     # world -> camera rows
        # place the camera so the tee pixel's ground ray hits the origin
        ray = self.ray(tee_px)
        s = height_m / -ray[2]
        if s <= 0:
            raise ValueError("tee pixel is above the horizon")
        self.C = -s * ray
        self.C[2] = height_m
        self.tee_dist = float(np.hypot(self.C[0], self.C[1]))
        self.target_az = self._target_dir(lateral_offset_m)

    def ray(self, px):
        xn, yn = (px[0] - self.cx) / self.f, (px[1] - self.cy) / self.f
        d = xn * self.right + yn * self.down + self.fwd
        return d / np.linalg.norm(d)

    def _target_dir(self, L):
        """Heading (rad, from +Y toward +X) of the target line through the tee such that the
        camera sits L metres to its right."""
        wx, wy = self.C[0], self.C[1]
        R = math.hypot(wx, wy)
        L = max(-R, min(R, L))
        phi = math.atan2(wy, wx)
        # camera right-of-line distance for heading a: wx*cos a - wy*sin a = R cos(a+phi)
        a1 = math.acos(L / R) - phi
        a2 = -math.acos(L / R) - phi
        cands = [math.atan2(math.sin(a), math.cos(a)) for a in (a1, a2)]
        return min(cands, key=abs)

    def project(self, P):
        P = np.atleast_2d(P)
        pc = (P - self.C) @ self.R.T
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.cx + self.f * pc[:, 0] / z
            v = self.cy + self.f * pc[:, 1] / z
        return np.stack([u, v], 1), z

    def describe(self):
        return dict(f_px=round(self.f, 1), pitch_deg=round(math.degrees(self.pitch), 2), roll_deg=round(math.degrees(self.roll), 2),
                    camera_xyz_m=[round(float(c), 2) for c in self.C],
                    camera_to_tee_m=round(self.tee_dist, 2),
                    target_heading_deg=round(math.degrees(self.target_az), 2))
