import dataclasses
"""3D ballistic flight model (gravity + quadratic drag + backspin lift) and a small numpy
Levenberg-Marquardt fitter. A 'legacy' 2D image-space model is kept for comparison."""
import math
import numpy as np


def simulate(v0, elev_deg, heading_rad, ball, t_max=12.0, tilt_deg=None, terrain=None):
    """Integrate until the ball meets the ground surface z = terrain(r) (flat if None)."""
    gz = (lambda q: 0.0) if terrain is None else (lambda q: float(terrain(math.hypot(q[0], q[1]))))
    k = ball.rho * math.pi * (ball.diameter / 2) ** 2 / (2 * ball.mass)
    tilt = math.radians(ball.tilt_deg if tilt_deg is None else tilt_deg)
    e = math.radians(elev_deg)
    v = v0 * np.array([math.cos(e) * math.sin(heading_rad), math.cos(e) * math.cos(heading_rad), math.sin(e)])
    p = np.zeros(3)
    z = np.array([0.0, 0.0, 1.0])

    def acc(v):
        sp = np.linalg.norm(v)
        # backspin axis: horizontal, to the right of travel; tilt rotates it about v
        axis = np.cross(v, z)
        n = np.linalg.norm(axis)
        axis = axis / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        vh = v / sp
        axis = axis * math.cos(tilt) + np.cross(vh, axis) * math.sin(tilt)
        lift = np.cross(axis, v)
        ln = np.linalg.norm(lift)
        lift = lift / ln if ln > 1e-9 else lift
        return -ball.g * z - k * ball.cd * sp * v + k * ball.cl * sp * sp * lift

    dt = ball.dt
    ts, ps = [0.0], [p.copy()]
    t = 0.0
    while t < t_max:
        k1v = acc(v); k1p = v
        k2v = acc(v + 0.5 * dt * k1v); k2p = v + 0.5 * dt * k1v
        k3v = acc(v + 0.5 * dt * k2v); k3p = v + 0.5 * dt * k2v
        k4v = acc(v + dt * k3v); k4p = v + dt * k3v
        pn = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        vn = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        t += dt
        hn = pn[2] - gz(pn)
        if hn < 0 and t > 0.1:
            h0 = p[2] - gz(p)
            a = h0 / (h0 - hn)
            ts.append(t - dt + a * dt); ps.append(p + a * (pn - p))
            break
        p, v = pn, vn
        ts.append(t); ps.append(p.copy())
    return np.array(ts), np.array(ps)


def interp_path(ts, ps, tq):
    tq = np.clip(np.asarray(tq, float), ts[0], ts[-1])
    return np.stack([np.interp(tq, ts, ps[:, i]) for i in range(3)], 1)


def lm(fun, x0, lo, hi, iters=60, eps=None):
    """Bounded Levenberg-Marquardt with forward-difference Jacobian (numpy only)."""
    x = np.array(x0, float)
    eps = eps if eps is not None else np.maximum(1e-4, 1e-4 * np.abs(x))
    r = fun(x); cost = r @ r; lam = 1e-2
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            xp = x.copy(); xp[j] += eps[j]
            J[:, j] = (fun(xp) - r) / eps[j]
        A = J.T @ J; g = J.T @ r
        improved = False
        for _ in range(10):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            xn = np.clip(x + step, lo, hi)
            rn = fun(xn); cn = rn @ rn
            if cn < cost:
                x, r, cost = xn, rn, cn; lam = max(lam / 3, 1e-7); improved = True
                break
            lam *= 4
        if not improved or np.linalg.norm(step) < 1e-7:
            break
    return x, r


class Fit3D:
    """Fit launch speed, elevation and heading (optionally spin-axis tilt) to tracked pixels."""

    def __init__(self, cam, ball, fps, impact_frame, carry_m, carry_w, terrain=None):
        self.cam, self.ball, self.fps, self.imp = cam, ball, fps, impact_frame
        self.terrain = terrain
        self.carry_m, self.carry_w = carry_m, carry_w
        # px per degree. Was 0.2: at the fitted ~33 deg that term (6.6 px) outweighed a whole
        # tracked point and biased the fade low; 0.05 keeps it a tie-breaker only.
        self.tilt_prior = 0.05
        self.tilt_max = 40.0
        self.fit_cl = True         # also fit the lift coefficient (spin rate is unknown)
        self.cl_bounds = (0.10, 0.35)

    def _res(self, x, frames, uv, landing_px, fit_tilt, w_land=3.0):
        v0, el, hd, dt0 = x[0], x[1], x[2], x[3]
        tilt = x[4] if fit_tilt else None
        ts, ps = simulate(v0, el, hd, self._ball(x, fit_tilt), tilt_deg=tilt, terrain=self.terrain)
        tq = (frames - self.imp - dt0) / self.fps
        P = interp_path(ts, ps, tq)
        proj, z = self.cam.project(P)
        r = [(proj - uv).ravel()]
        carry = np.hypot(*ps[-1, :2])
        if self.carry_m is not None:
            r.append([self.carry_w * (carry - self.carry_m)])
        if landing_px is not None:
            lp, _ = self.cam.project(ps[-1])
            r.append(w_land * (lp[0] - np.asarray(landing_px)))
        if fit_tilt:
            r.append([self.tilt_prior * x[4]])                     # weak prior: straight
        return np.concatenate([np.ravel(a) for a in r])

    def _ball(self, x, fit_tilt):
        if not self.fit_cl:
            return self.ball
        return dataclasses.replace(self.ball, cl=float(x[5 if fit_tilt else 4]))

    def fit(self, frames, uv, landing_px=None, fit_tilt=False):
        frames = np.asarray(frames, float); uv = np.asarray(uv, float)
        best = None
        tgt = self.cam.target_az
        for el in (16, 24, 32):
            for dh in (-20, -8, 4, 16):
                for v0 in (48,):
                    x0 = [v0, el, tgt + math.radians(dh), 0.0] + ([0.0] if fit_tilt else []) \
                         + ([self.ball.cl] if self.fit_cl else [])
                    r = self._res(np.array(x0), frames, uv, landing_px, fit_tilt)
                    if best is None or r @ r < best[1]:
                        best = (x0, r @ r)
        lo = [20, 3, -1.5, -1.0] + ([-self.tilt_max] if fit_tilt else [])
        hi = [90, 60, 1.5, 1.0] + ([self.tilt_max] if fit_tilt else [])
        if self.fit_cl:
            lo.append(self.cl_bounds[0]); hi.append(self.cl_bounds[1])
        f = lambda x: self._res(x, frames, uv, landing_px, fit_tilt)
        x, r = lm(f, best[0], np.array(lo), np.array(hi))
        return self.result(x, fit_tilt)

    def result(self, x, fit_tilt):
        tilt = x[4] if fit_tilt else self.ball.tilt_deg
        self.dt0 = float(x[3])
        ball = self._ball(x, fit_tilt)
        ts, ps = simulate(x[0], x[1], x[2], ball, tilt_deg=tilt, terrain=self.terrain)
        land = ps[-1]
        land_px, _ = self.cam.project(land)
        rel = math.degrees(x[2] - self.cam.target_az)
        return dict(v0_mps=float(x[0]), elev_deg=float(x[1]), heading_rel_target_deg=float(rel),
                    tilt_deg=float(tilt), cl=float(ball.cl), hang_s=float(ts[-1]), carry_m=float(np.hypot(*land[:2])),
                    apex_m=float(ps[:, 2].max()), landing_elev_m=float(land[2]),
                    landing_elev_ft=float(land[2] / 0.3048), carry_yd=float(np.hypot(*land[:2]) / 0.9144), landing_world_m=[float(v) for v in land],
                    landing_px=[float(land_px[0, 0]), float(land_px[0, 1])],
                    impact_offset_frames=float(x[3]),
                    landing_frame=float(self.imp + x[3] + ts[-1] * self.fps), ts=ts, ps=ps)

    def image_path(self, res, frames):
        tq = (np.asarray(frames, float) - self.imp - res["impact_offset_frames"]) / self.fps
        P = interp_path(res["ts"], res["ps"], tq)
        uv, z = self.cam.project(P)
        return uv


class Legacy2D:
    """The original model: image-space parabola, mirrored about the apex, hand-set hang time
    and landing row. Kept only for comparison."""

    def __init__(self, fps, impact_frame, tee_px, hang_s, landing_row):
        self.fps, self.imp, self.tee = fps, impact_frame, tee_px
        self.T, self.yl = hang_s, landing_row

    def fit(self, frames, uv):
        t = (np.asarray(frames, float) - self.imp) / self.fps
        uv = np.asarray(uv, float)
        T, y0, yl = self.T, self.tee[1], self.yl
        # y(t) = y0 + (yl-y0) t/T + a t (t - T): one free curvature parameter, LSQ on tracked y
        basis = t * (t - T)
        a = np.sum(basis * (uv[:, 1] - y0 - (yl - y0) * t / T)) / np.sum(basis ** 2)
        self.a = a
        # x: linear in t (a true image parabola), fitted to the tracked points
        self.b, self.x0 = np.polyfit(t[-10:], uv[-10:, 0], 1)   # late (sky) points
        self.t_apex = (T * a - (yl - y0) / T) / (2 * a)
        self.x_apex = self.x0 + self.b * self.t_apex
        return self

    def at(self, frames):
        t = (np.asarray(frames, float) - self.imp) / self.fps
        T, y0, yl = self.T, self.tee[1], self.yl
        y = y0 + (yl - y0) * t / T + self.a * t * (t - T)
        x = self.x0 + self.b * t     # symmetric image parabola about the apex column
        return np.stack([x, y], 1)

    def landing(self):
        return self.at([self.imp + self.T * self.fps])[0], self.imp + self.T * self.fps
