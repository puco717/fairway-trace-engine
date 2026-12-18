#!/usr/bin/env python3
"""Fairway Trace prototype runner.

  python run.py                        # automatic mode (no tap), Blue tee
  python run.py --landing 495,343      # optional landing anchor (user tap)
  python run.py --mode legacy          # old 2D mirrored-parabola model
"""
import argparse, csv, json, math, os, sys, time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fairway import config as C
from fairway.config import Config
from fairway.detector import BallDetector
from fairway.tracker import BallTracker, find_tee_and_impact, DETECTED, PREDICTED, LANDED, EXITED
from fairway.camera import PinholeCamera
from fairway.trajectory3d import Fit3D, Legacy2D
from fairway import renderer as R
from fairway import shottracer as ST
from fairway import terrain as TR
from fairway import ground_overlay as GO
from fairway import hazards as HZ
from fairway.trajectory3d import interp_path

ST_LANDING = (495.0, 343.0)          # Shot Tracer endpoint (reference only, NOT ground truth)
# GROUND TRUTH (corrected): FRONT bunker, the white sand immediately beyond the water hazard.
# Measured from frame 0 by HSV mask (S<60, V>170): bbox x 480-527, y 366-382; water band y 388-414.
TARGET = dict(name="front bunker (past water)", centroid=(506.5, 375.0), bbox=(480, 366, 527, 382))
COL = dict(track=(0, 215, 255), auto=(255, 200, 0), legacy=(255, 0, 255), anchor=(0, 255, 0),
           st=(0, 0, 255), cand=(255, 255, 0))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    return frames, fps


_AIM = {}   # terrain used to place the target line (tee -> TARGET ground point)


def aim_at_target(cam, terrain):
    """Target line = tee -> front-bunker ground point (was: tee->camera line, i.e. the
    camera's own position, which says nothing about where the hole is)."""
    P = TR.ground_point(cam, TARGET["centroid"], terrain)
    if P is not None:
        cam.target_az = math.atan2(P[0], P[1])
    return P


def make_cam(cfg, tee, W, H, **kw):
    c = cfg.camera
    p = dict(hfov_deg=c.hfov_deg, horizon_row=c.horizon_row, height_m=c.height_m,
             lateral_offset_m=c.lateral_offset_m, roll_deg=c.roll_deg)
    p.update(kw)
    cam = PinholeCamera(W, H, p["hfov_deg"], p["horizon_row"], p["height_m"], tee, p["lateral_offset_m"], p["roll_deg"])
    if "terrain" in _AIM:
        aim_at_target(cam, _AIM["terrain"])
    return cam


def strip(res):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k not in ("ts", "ps")}


def errors(path_fn, tips, curve):
    """Time-aligned error at each Shot Tracer growth tip, plus nearest distance to our curve."""
    rows = []
    for f, x, y in tips:
        p = path_fn([f])[0]
        d_near = float(np.min(np.hypot(curve[:, 0] - x, curve[:, 1] - y)))
        rows.append(dict(frame=int(f), t_s=round(f / 30.0, 2), st_x=round(x, 1), st_y=round(y, 1),
                         our_x=round(float(p[0]), 1), our_y=round(float(p[1]), 1),
                         dx=round(float(p[0] - x), 1), dy=round(float(p[1] - y), 1),
                         err_px=round(float(math.hypot(p[0] - x, p[1] - y)), 1),
                         nearest_px=round(d_near, 1)))
    return rows


def lateral_report(cam, terrain, res):
    B = TR.ground_point(cam, TARGET["centroid"], terrain)
    L = np.array(res["landing_world_m"])
    az_b, az_l = math.atan2(B[0], B[1]), math.atan2(L[0], L[1])
    d = float(np.linalg.norm(B - cam.C))
    # signed lateral miss perpendicular to the tee->bunker line (+ = right)
    u = np.array([math.cos(az_b), -math.sin(az_b)])
    lat = float(L[:2] @ u)
    lp = np.array(res["landing_px"]); c = np.array(TARGET["centroid"])
    return dict(target_heading_deg=round(math.degrees(az_b), 2), landing_heading_deg=round(math.degrees(az_l), 2),
                launch_heading_rel_target_deg=round(res["heading_rel_target_deg"], 2),
                lateral_miss_m=round(lat, 2), lateral_miss_yd=round(lat / 0.9144, 2),
                yd_per_px_at_bunker=round(d / cam.f / 0.9144, 3),
                dx_px=round(float(lp[0] - c[0]), 1), dy_px=round(float(lp[1] - c[1]), 1),
                dx_yd=round(float(lp[0] - c[0]) * d / cam.f / 0.9144, 2),
                dy_yd=round(float(res["carry_yd"] - np.hypot(*B[:2]) / 0.9144), 2),
                inside_bbox=bool(TARGET["bbox"][0] <= lp[0] <= TARGET["bbox"][2] and TARGET["bbox"][1] <= lp[1] <= TARGET["bbox"][3]),
                camera_xyz_m=[round(float(v), 2) for v in cam.C])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tee", default="Blue", choices=sorted(C.TEES))
    ap.add_argument("--landing", default=None, help="optional landing anchor 'x,y' in px")
    ap.add_argument("--mode", default="auto", choices=["auto", "legacy"])
    ap.add_argument("--video", default=C.VIDEO)
    ap.add_argument("--out", default=C.OUT_DIR)
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--carry-yds", type=float, default=148.0, help="measured carry (yd); 148 = front bunker centre")
    ap.add_argument("--terrain", default="slope", choices=["flat", "slope"])
    ap.add_argument("--no-carry", action="store_true", help="fit-only: no carry constraint")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--scoreboard", default="on", choices=["on", "off"], help="score bug top-left of camera view")
    ap.add_argument("--sb-hole", type=int, default=11)
    ap.add_argument("--sb-par", type=int, default=3)
    ap.add_argument("--sb-player", default="PLAYER", help="placeholder name")
    ap.add_argument("--sb-to-par", type=int, default=0, help="running score vs par before this hole (placeholder 0 = E)")
    ap.add_argument("--sb-thru", type=int, default=10, help="holes completed (placeholder)")
    ap.add_argument("--sb-strokes-before", type=int, default=0)
    ap.add_argument("--sb-club", default="", help="club for this shot, e.g. '7 IRON' (empty = hide)")
    ap.add_argument("--sb-drive-yds", type=float, default=None,
                    help="manual tee-shot drive distance (yd) for score-bug DRIVE row; omit to use tracker")
    ap.add_argument("--sb-to-hole-yds", type=float, default=None,
                    help="manual remaining-to-pin (yd) after tee shot; omit to use tracker")
    ap.add_argument("--pin-marker", default="on", choices=["on", "off"], help="static pin marker over the green")
    ap.add_argument("--pin-style", default="tohole", choices=["tohole", "neon"],
                    help="pin graphic: PGA 'TO HOLE' flag (default) or prior neon badge")
    ap.add_argument("--yardage-markers", default="on", choices=["on", "off"], help="water/bunker/green-front yardage markers")
    ap.add_argument("--hole-map", default="on", choices=["on", "off"], help="TV-style hole overview panel at right")
    ap.add_argument("--hole-data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "holes", "horseshoe_bend_11.json"))
    ap.add_argument("--flyover", default="off", choices=["on", "off"], help="post-shot stylized 3D flyover after the clip (default off; use run_flyover.py for standalone)")
    ap.add_argument("--flyover-secs", type=float, default=9.0, help="moving portion of the flyover (seconds)")
    ap.add_argument("--flyover-hold-secs", type=float, default=1.75, help="hold final flyover framing (seconds)")
    ap.add_argument("--faces", default="off", choices=["on", "off"],
                    help="optional face-recognition / round-session layer (default off; existing renders unchanged)")
    ap.add_argument("--session", default=None,
                    help="round session directory (session.json + embeddings.npy); required when --faces on")
    ap.add_argument("--face-stride", type=int, default=5,
                    help="run face detection every N frames when --faces on")
    ap.add_argument("--face-max-side", type=int, default=480,
                    help="max image side for face detection (speed)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = Config(tee=a.tee, carry_yds=a.carry_yds)
    anchor = tuple(float(v) for v in a.landing.split(",")) if a.landing else None

    faces_rt = None
    faces_rep = None
    if a.faces == "on":
        from fairway.faces_play import try_load
        if not a.session:
            log("faces=on but --session missing; face layer disabled (fail soft)")
        else:
            faces_rt = try_load(a.session, stride=a.face_stride, max_side=a.face_max_side)
            if faces_rt is None:
                log("faces=on but session/models unavailable; face layer disabled (fail soft)")
            else:
                log("faces: session %s  golfers=%d  models=%s" % (
                    faces_rt.session.session_id, len(faces_rt.session.golfers),
                    "ok" if faces_rt.face_id.available else faces_rt.face_id.error))

    log("loading video")
    frames, fps = load_video(a.video)
    H, W = frames[0].shape[:2]
    gray = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    tee, impact = find_tee_and_impact(gray, cfg.tracker)
    log(f"tee ball {tee[0]:.0f},{tee[1]:.0f}  impact frame {impact} ({impact / fps:.2f}s)")

    det = BallDetector(gray, cfg.detector)
    tracker = BallTracker(det, cfg.tracker, H, W)
    pts = tracker.track(impact, tee, len(frames) - 1)
    D = [p for p in pts if p.state == DETECTED]
    fr = np.array([p.frame for p in D], float)
    uv = np.array([(p.x, p.y) for p in D])
    log(f"tracked {len(D)} detections, frames {[p.frame for p in D]}")

    terrain, terrain_rep = None, dict(model="flat", horizon_row=cfg.camera.horizon_row)
    if a.terrain == "slope":
        terrain, hz, terrain_rep = TR.fit_slope(lambda h: make_cam(cfg, tee, W, H, horizon_row=h))
        terrain_rep["model"] = "slope"
        cfg.camera.horizon_row = hz
        log(f"slope terrain: horizon row {hz:.1f}, {terrain.describe()}")
    # scene verticals -> pitch/roll check (roll is applied; pitch is only reported because the
    # tree-trunk keystone is weak evidence and the horizon comes from the terrain anchors)
    from fairway.scene_orient import measure_leans, fit_pitch_roll
    orient = [fit_pitch_roll(measure_leans(frames[k]), W, make_cam(cfg, tee, W, H).f) for k in (30, 100, 150, 200)]
    orient_rep = dict(per_frame=[{k: round(v, 2) for k, v in o.items() if k != "bands"} for o in orient],
                      roll_deg_mean=round(float(np.mean([o["roll_deg"] for o in orient])), 2),
                      pitch_deg_mean=round(float(np.mean([o["pitch_deg"] for o in orient])), 2))
    log(f"scene verticals: roll {orient_rep['roll_deg_mean']} deg, pitch {orient_rep['pitch_deg_mean']} deg")
    cfg.camera.roll_deg = orient_rep["roll_deg_mean"]
    _AIM["terrain"] = terrain
    cam = make_cam(cfg, tee, W, H)
    carry_m = None if a.no_carry else cfg.carry_m
    fit = Fit3D(cam, cfg.ball, fps, impact, carry_m, cfg.carry_weight_px_per_m, terrain=terrain)
    # displayed yardage along the bunker column: flat vs slope vs empirical formula
    flat_cam = make_cam(cfg, tee, W, H, horizon_row=330.0)
    yard_rows = []
    for v in (340, 350, 360, 366, 375, 382, 390, 414):
        yf = TR.pixel_yards(flat_cam, (TR.ANCHOR_COL, v), None)
        ys = TR.pixel_yards(cam, (TR.ANCHOR_COL, v), terrain) if terrain else None
        yard_rows.append(dict(row=v, flat_h330_yd=round(yf, 1) if yf else None,
                              slope_yd=round(ys, 1) if ys else None,
                              empirical_yd=round(40759 / (v - 99.6), 1)))
    terrain_rep["yardage_by_row"] = yard_rows
    log("fitting 3D auto model")
    auto = fit.fit(fr, uv, fit_tilt=True)          # curvature (spin-axis tilt) inferred from track
    _e = fit.image_path(auto, fr) - uv
    auto.update(track_rms_px=float(np.sqrt((_e ** 2).mean())), track_rms_x_px=float(np.sqrt((_e[:, 0] ** 2).mean())),
                track_rms_y_px=float(np.sqrt((_e[:, 1] ** 2).mean())),
                track_dx_trend_px_per_frame=float(np.polyfit(fr, _e[:, 0], 1)[0]))
    log("fitting 3D auto-straight model (tilt fixed 0)")
    straight = fit.fit(fr, uv)
    log(f"auto landing px {auto['landing_px']} frame {auto['landing_frame']:.1f}")
    anch = None
    if anchor:
        log("fitting 3D anchored model (free spin-axis tilt)")
        anch = fit.fit(fr, uv, landing_px=anchor, fit_tilt=True)
    legacy = Legacy2D(fps, impact, tee, cfg.legacy_hang_s, cfg.legacy_landing_row).fit(fr, uv)
    leg_land, leg_frame = legacy.landing()

    # Shot Tracer reference
    log("extracting Shot Tracer red path")
    stf, _ = load_video(C.SHOT_TRACER_VIDEO)
    off, offs = ST.frame_offset(gray, stf)
    st_final, st_asc, st_desc, st_tips = ST.extract(stf, off)
    st_frame_land = float(st_tips[-1][0]) if len(st_tips) else None
    st_tip_land = st_tips[-1].tolist()
    # impact in the ST video (teed ball vanish)
    st_gray = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in stf[:120]])
    xi, yi = int(tee[0]), int(tee[1])
    mx = st_gray[:, yi - 5:yi + 6, xi - 5:xi + 6].reshape(len(st_gray), -1).max(1)
    st_impact = int(np.argmax(mx < np.median(mx[:20]) - 4))
    st_final_bgr = stf[st_final]
    del stf

    primary = auto if a.mode == "auto" and anch is None else (anch if a.mode == "auto" else None)
    fine = np.arange(impact, impact + 8 * fps, 0.25)

    def path_auto(f):
        return fit.image_path(auto, f)

    def path_anch(f):
        return fit.image_path(anch, f)

    def path_leg(f):
        return legacy.at(f)

    if primary is not None:
        prim_path, prim_land_frame = (path_auto if primary is auto else path_anch), primary["landing_frame"]
        prim_land_px = primary["landing_px"]
    else:
        prim_path, prim_land_frame, prim_land_px = path_leg, leg_frame, leg_land.tolist()

    # descending-only tips (after the ball left the frame) for the error table
    tips_desc = st_tips[st_tips[:, 0] > fr.max() + 1] if len(st_tips) else st_tips
    tips_asc = st_tips[st_tips[:, 0] <= fr.max() + 1] if len(st_tips) else st_tips
    curve_auto = path_auto(np.arange(impact, auto["landing_frame"], 0.25))
    curve_leg = path_leg(np.arange(impact, leg_frame, 0.25))
    path_str = lambda f: fit.image_path(straight, f)
    curve_str = path_str(np.arange(impact, straight["landing_frame"], 0.25))
    err = dict(auto=errors(path_auto, tips_desc, curve_auto), auto_straight=errors(path_str, tips_desc, curve_str),
               legacy=errors(path_leg, tips_desc, curve_leg))
    if anch:
        curve_an = path_anch(np.arange(impact, anch["landing_frame"], 0.25))
        err["anchor"] = errors(path_anch, tips_desc, curve_an)
    # our tracked points vs Shot Tracer ascending line (nearest)
    asc_err = [round(float(np.min(np.hypot(st_asc[:, 0] - x, st_asc[:, 1] - y))), 1) for x, y in uv]

    def land_err(px, frame):
        return dict(landing_px=[round(px[0], 1), round(px[1], 1)], landing_frame=round(frame, 1),
                    landing_time_s=round(frame / fps, 2), hang_s=round((frame - impact) / fps, 2),
                    dx_px=round(px[0] - ST_LANDING[0], 1), dy_px=round(px[1] - ST_LANDING[1], 1),
                    err_px=round(math.hypot(px[0] - ST_LANDING[0], px[1] - ST_LANDING[1]), 1),
                    dt_s=round((frame - st_frame_land) / fps, 2) if st_frame_land else None)

    def tgt_err(px):
        cx, cy = TARGET["centroid"]; x0, y0, x1, y1 = TARGET["bbox"]
        return dict(dx_px=round(px[0] - cx, 1), dy_px=round(px[1] - cy, 1),
                    err_px=round(math.hypot(px[0] - cx, px[1] - cy), 1),
                    inside_bbox=bool(x0 <= px[0] <= x1 and y0 <= px[1] <= y1))
    landing_vs_target = dict(auto=tgt_err(auto["landing_px"]), auto_straight=tgt_err(straight["landing_px"]),
                             legacy=tgt_err(leg_land.tolist()), shot_tracer_endpoint=tgt_err(ST_LANDING))
    if anch:
        landing_vs_target["anchor"] = tgt_err(anch["landing_px"])
    landing = dict(auto=land_err(auto["landing_px"], auto["landing_frame"]),
                   auto_straight=land_err(straight["landing_px"], straight["landing_frame"]),
                   legacy=land_err(leg_land.tolist(), leg_frame))
    if anch:
        landing["anchor"] = land_err(anch["landing_px"], anch["landing_frame"])

    # sensitivity (one-at-a-time) of the automatic landing to camera / ball assumptions
    sens = []
    if not a.no_sensitivity:
        log("sensitivity sweep")
        import copy
        def run_var(name, val, cam_kw=None, ball_kw=None, prior=None):
            b = copy.deepcopy(cfg.ball)
            for k, v in (ball_kw or {}).items():
                setattr(b, k, v)
            cm = make_cam(cfg, tee, W, H, **(cam_kw or {}))
            f2 = Fit3D(cm, b, fps, impact, carry_m, cfg.carry_weight_px_per_m, terrain=terrain)
            if prior is not None:
                f2.tilt_prior = prior
            r = f2.fit(fr, uv, fit_tilt=True)
            rms = float(np.sqrt(np.mean(np.sum((f2.image_path(r, fr) - uv) ** 2, 1))))
            sens.append(dict(param=name, value=val, landing_x=round(r["landing_px"][0], 1),
                             landing_y=round(r["landing_px"][1], 1), landing_frame=round(r["landing_frame"], 1),
                             hang_s=round(r["hang_s"], 2), tilt=round(r["tilt_deg"], 1), v0=round(r["v0_mps"], 1), elev=round(r["elev_deg"], 1),
                             fit_rms_px=round(rms, 1),
                             dx_vs_bunker=round(r["landing_px"][0] - ST_LANDING[0], 1)))
            log(f"  {name}={val}: x={r['landing_px'][0]:.0f} y={r['landing_px'][1]:.0f} rms={rms:.1f}")
        for v in (60, 62, 69, 72):
            run_var("hfov_deg", v, cam_kw=dict(hfov_deg=v))
        for v in (300, 315, 345, 360):
            run_var("horizon_row", v, cam_kw=dict(horizon_row=v))
        for v in (1.3, 1.7):
            run_var("height_m", v, cam_kw=dict(height_m=v))
        for v in (-3.0, 3.0):
            run_var("lateral_offset_m", v, cam_kw=dict(lateral_offset_m=v))
        for cd, cl in ((0.22, 0.15), (0.30, 0.24)):
            run_var("cd/cl", f"{cd}/{cl}", ball_kw=dict(cd=cd, cl=cl))
        for pr in (0.0, 1.0):
            run_var("tilt_prior_px_per_deg", pr, prior=pr)

    # ---------- track log ----------
    log("writing track_log.csv")
    by_frame = {p.frame: p for p in pts}
    land_f = prim_land_frame
    rows = []
    conf = 1.0
    for t in range(impact, min(len(frames), int(math.ceil(land_f)) + 1)):
        p = by_frame.get(t)
        pa = path_auto([t])[0]; pl = path_leg([t])[0]
        pp = prim_path([t])[0]
        if p is not None and p.state == DETECTED:
            st, x, y, conf = DETECTED, p.x, p.y, 1.0
        elif t == impact:
            st, x, y, conf = DETECTED, tee[0], tee[1], 1.0
        else:
            conf *= cfg.tracker.conf_decay if t <= fr.max() else 0.98
            st, x, y = PREDICTED, pp[0], pp[1]
        if t >= math.floor(land_f):
            st = LANDED
        rows.append(dict(frame=t, time_s=round(t / fps, 3), state=st, x=round(float(x), 1), y=round(float(y), 1),
                         confidence=round(conf, 3), area=p.area if p is not None else 0,
                         contrast=round(p.contrast, 1) if p is not None else 0,
                         auto_x=round(float(pa[0]), 1), auto_y=round(float(pa[1]), 1),
                         legacy_x=round(float(pl[0]), 1), legacy_y=round(float(pl[1]), 1),
                         in_frame=int(0 <= x < W and 0 <= y < H)))
    with open(os.path.join(a.out, "track_log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---------- ground overlay (terrain-following) ----------
    prim3 = primary if a.mode == "auto" else None
    def prim_world(frs):
        tq = (np.asarray(frs, float) - impact - prim3["impact_offset_frames"]) / fps
        return interp_path(prim3["ts"], prim3["ps"], tq)
    ticks = GO.tick_points(cam, terrain, cam.target_az, (50, 100, 128, 148)) if prim3 else []
    overlay = None
    if prim3:
        land3 = np.array(prim3["landing_world_m"])
        n_land = GO.normal(terrain, land3[:2])
        samp = []
        for frac in (0.2, 0.4, 0.6, 0.8, 0.95):
            P = prim3["ps"][int(frac * (len(prim3["ps"]) - 1))]
            g = GO.project(cam, GO.ground_under(P, terrain))[0]
            gf = GO.project(cam, GO.ground_under(P, None))[0]
            samp.append(dict(frac_of_flight=frac, r_yd=round(float(np.hypot(*P[:2]) / 0.9144), 1),
                             ball_z_m=round(float(P[2]), 2), terrain_z_m=round(float(terrain(np.hypot(*P[:2]))) if terrain else 0.0, 2),
                             shadow_px_terrain=[round(float(v), 1) for v in g],
                             shadow_px_flat_z0=[round(float(v), 1) if np.isfinite(v) else None for v in gf],
                             diff_px=round(float(np.hypot(*(g - gf))), 1) if np.isfinite(gf).all() else "flat point above horizon"))
        ring_c = GO.project(cam, land3[None])[0]
        overlay = dict(
            audit=("Before: flight line = projection of the 3D ball path (already terrain-correct since the slope "
                   "intersection fix); landing marker = screen-space 8 px circle / cross of constant size (no "
                   "perspective, no ground plane, so it read as floating); no ground shadow, no ticks, constant line "
                   "width. Nothing used z=0 for drawing, but nothing tied the overlay to the ground either."),
            landing_world_m=[round(float(v), 2) for v in land3],
            landing_normal=[round(float(v), 3) for v in n_land],
            local_slope_deg=round(math.degrees(math.acos(n_land[2])), 2),
            ring_radius_m=1.0,
            ring_center_px=[round(float(v), 2) for v in ring_c],
            landing_px=[round(float(v), 2) for v in prim3["landing_px"]],
            ring_center_minus_landing_px=round(float(np.hypot(*(ring_c - np.array(prim3["landing_px"])))), 4),
            shadow_samples=samp,
            ticks=[dict(yd=t["yd"], px=[round(float(v), 1) for v in t["center_px"]],
                        z_ft=round(float(t["world"][2] / 0.3048), 1)) for t in ticks],
            tick_check=dict(expected=dict(water_128yd_row=414, bunker_148yd_row=375)))
        log(f"overlay: ring centre {ring_c} vs landing {prim3['landing_px']}; ticks " +
            ", ".join(f"{t['yd']}yd->{np.round(t['center_px'],1)}" for t in ticks))
    # ---------- hazards / bunker interaction ----------
    pre = np.median(np.stack(frames[max(0, impact - 200):impact - 10:20]), 0).astype(np.uint8)
    sand = HZ.segment_sand(pre, (455, 350, 555, 400), seed_px=TARGET["centroid"])
    hazards = [HZ.Hazard("front bunker", "bunker", sand, source="sand segmentation (median of pre-swing frames)")
               .map_to_terrain(cam, terrain)] if sand is not None else []
    hz_rep, splash, lie_state = dict(hazards=[h.describe() for h in hazards]), None, None
    if prim3:
        land3 = np.array(prim3["landing_world_m"])
        desc = HZ.descent_angle_deg(prim3["ps"], terrain)
        ev = HZ.evaluate(hazards, prim3["landing_px"], land3, desc)
        hz_rep.update(primary=dict(ev, descent_to_ground_deg=round(desc, 1),
                                   trigger_frame=(int(math.ceil(prim3["landing_frame"])) if ev["hit"] else None)))
        neg = {}
        for nm, res_ in (("auto_straight", straight), ("anchored", anch)):
            if res_:
                neg[nm] = dict(landing_px=[round(v, 1) for v in res_["landing_px"]],
                               **HZ.evaluate(hazards, res_["landing_px"], np.array(res_["landing_world_m"]),
                                             HZ.descent_angle_deg(res_["ps"], terrain)))
        neg["legacy_2d"] = dict(landing_px=[round(float(v), 1) for v in leg_land], **HZ.evaluate(hazards, leg_land))
        neg["shot_tracer_endpoint"] = dict(landing_px=list(ST_LANDING), **HZ.evaluate(hazards, ST_LANDING))
        hz_rep["other_landings"] = neg
        if ev["hit"] and ev["kind"] == "bunker":
            v_in = (prim3["ps"][-1] - prim3["ps"][-2]) / (prim3["ts"][-1] - prim3["ts"][-2])
            splash = HZ.Splash(land3, terrain, v_in, duration_s=1.15, seed=11)
            lie_state = ev["lie"]
            hz_rep["splash"] = dict(style="realistic", duration_s=splash.dur, particles=len(splash.v), seed=11, scale=HZ.Splash.SCALE,
                                    start_frame=hz_rep["primary"]["trigger_frame"],
                                    end_frame=int(math.ceil(prim3["landing_frame"] + splash.dur * fps)),
                                    note="realistic sand spray (~%.1fx original, denser forward fan, grains only)" % HZ.Splash.SCALE)
        log(f"hazard: {hz_rep['primary']}")
    # ---------- hole overview map ----------
    hmap, hm_rep, hm_pathfn = None, None, None
    if a.hole_map == "on" and prim3:
        from fairway import hole_map as HM
        hmap = HM.HoleMap(HM.load(a.hole_data), size=(220, 400), header_h=48)
        # inset top-left of panel inside 1280x720: bottom-right grass, clear of scorebug/flyouts/golfer
        hm_org = (W - hmap.W - 16, H - hmap.H - 16)  # (1044, 304) at 1280x720
        Pt = TR.ground_point(cam, TARGET["centroid"], terrain)
        rot = hmap.align(Pt[:2])
        def hm_pathfn(upto):
            frs = np.append(np.arange(impact, min(upto, prim3["landing_frame"]), 0.25), min(upto, prim3["landing_frame"]))
            Pw = prim_world(frs); ok = np.isfinite(Pw).all(1)
            return hmap.world_to_hole(Pw[ok]), int(np.sum(frs[ok] <= fr.max()))
        land_h = hmap.world_to_hole(np.array(prim3["landing_world_m"]))[0]
        fb = hmap.front_bunker(); full, ntr = hm_pathfn(prim3["landing_frame"])
        inside = HZ.point_in_polygon(tuple(land_h), fb)
        lat = full[:, 0] - np.interp(full[:, 1], [0, fb.mean(0)[1]], [0, fb.mean(0)[0]])
        hm_rep = dict(data=os.path.relpath(a.hole_data, os.path.dirname(os.path.abspath(__file__))),
                      source=hmap.d.get("source"), layout="inset %dx%d at (%d,%d) inside the %dx%d camera view (no side panel)" % (hmap.W, hmap.H, hm_org[0], hm_org[1], W, H),
                      inset_org_px=list(hm_org), inset_size_px=[hmap.W, hmap.H],
                      world_to_map_rotation_deg=round(rot, 2),
                      alignment="sim-world bearing of measured bunker centre (%.1f yd) rotated onto map tee->front-bunker-centroid bearing (%.1f yd); scale fixed 1 yd = 0.9144 m"
                                % (math.hypot(*Pt[:2]) / 0.9144, math.hypot(*fb.mean(0))),
                      map_landing_yd=[round(float(v), 2) for v in land_h],
                      map_front_bunker_centroid_yd=[round(float(v), 2) for v in fb.mean(0)],
                      map_front_bunker_bbox_yd=[round(float(fb[:, 0].min()), 1), round(float(fb[:, 1].min()), 1), round(float(fb[:, 0].max()), 1), round(float(fb[:, 1].max()), 1)],
                      endpoint_inside_map_front_bunker=bool(inside),
                      max_fade_vs_target_line_yd=round(float(lat[np.argmax(np.abs(lat))]), 1),
                      timing=dict(starts_frame=impact, tracked_until_frame=int(fr.max()), lands_frame=round(float(prim3["landing_frame"]), 2),
                                  marker_frame=int(math.ceil(prim3["landing_frame"])), frame_clock="same prim_world(frame) as 3D overlay"))
        log(f"hole map: {hm_rep}")
    rs_sb = None
    if a.scoreboard == "on":
        from fairway import scoreboard as SB
        rs_sb = SB.RoundState(hole=a.sb_hole, par=a.sb_par, tee=a.tee, card_yd=C.TEES[a.tee], carry_yd=a.carry_yds,
                              player=a.sb_player, to_par=a.sb_to_par, thru=a.sb_thru, strokes_before=a.sb_strokes_before,
                              club=(a.sb_club or "").strip(),
                              drive_yd=a.sb_drive_yds, to_hole_yd=a.sb_to_hole_yds,
                              drive_source=("manual" if (a.sb_drive_yds is not None or a.sb_to_hole_yds is not None) else ""))
    sb_rep = None if not rs_sb else dict(
        round_state=vars(rs_sb), PLACEHOLDER="player name, running score (E) and thru (10) are neutral placeholders, not a real round",
        running_score_display=SB.fmt_to_par(rs_sb.to_par), stroke_increments_at_frame=impact,
        stroke_increments_at_s=round(impact / fps, 3), strokes_end_of_clip=SB.strokes_at(rs_sb, len(frames) - 1, impact),
        hole_finished=False, note="ball in front bunker (buried lie) after landing -> hole not auto-scored",
        replaces="top-left header 'Hole 11 . Par 3 . 148 yds carry (Blue) . 165 card' - all four items kept in the bug",
        lie_read_in_bug=True, lie_read_text=SB.lie_label(hz_rep.get("primary", {}).get("hazard"), lie_state) if lie_state else None,
        floating_lie_label=False, club=rs_sb.club or None,
        club_note=("reference shot hit with " + rs_sb.club) if rs_sb.club else None)
    pin_P, pin_rep = None, None
    if a.pin_marker == "on":
        from fairway import pin_marker as PM
        from fairway import hole_map as _HM
        _hd = _HM.load(a.hole_data)
        pin_P, _rot, pin_yd = PM.pin_world(_hd, TR.ground_point(cam, TARGET["centroid"], terrain)[:2], terrain)
        pin_px = GO.project(cam, pin_P[None])[0]
        pin_rep = dict(method="projected: map green centre (no flag detected in pre-swing frames) -> world via map alignment (rot %.2f deg) -> slope terrain -> camera" % _rot,
                       flag_detected=False, confidence="medium: distance from map/terrain (green knot 168 yd, -20 ft); lateral from map alignment; exact pin position on the day unknown",
                       yardage_label="%d YDS" % round(pin_yd), yardage_source="map green centre, tee->green %.1f yd" % pin_yd,
                       world_m=[round(float(v), 2) for v in pin_P], base_px=[round(float(v), 1) for v in pin_px],
                       style=a.pin_style, ring_radius_m=(3.0 if a.pin_style == "neon" else 0.0), scale=0.6,
                       visible='frames 0..impact-1 (hard cut at impact); gone from impact onward',
                       hide_at_frame=int(impact))
        log(f"pin: {pin_rep}")
    # Finish drive / TO HOLE from tracker when not supplied manually (par 4/5 only; roll not modelled)
    if rs_sb is not None and rs_sb.par != 3 and prim3 is not None:
        if rs_sb.drive_yd is None:
            rs_sb.drive_yd = float(prim3.get("carry_yd", a.carry_yds))
            rs_sb.drive_source = (rs_sb.drive_source or "tracker_carry") + "_no_roll"
        if rs_sb.to_hole_yd is None and pin_P is not None:
            Lw = np.asarray(prim3["landing_world_m"], float)
            rs_sb.to_hole_yd = round(float(np.linalg.norm(Lw[:2] - np.asarray(pin_P)[:2]) / TR.YD), 1)
            if "manual" in (rs_sb.drive_source or "") and a.sb_to_hole_yds is None:
                rs_sb.drive_source = "manual+tracker_to_hole_no_roll"
            elif not rs_sb.drive_source:
                rs_sb.drive_source = "tracker_carry_no_roll"
        if sb_rep is not None:
            sb_rep["round_state"] = vars(rs_sb)
            sb_rep["drive_row"] = dict(
                shown_when="par!=3 and tee shot rested (or strokes_before>=1)",
                drive_yd=rs_sb.drive_yd, to_hole_yd=rs_sb.to_hole_yd,
                source=rs_sb.drive_source,
                note="DRIVE uses carry/landing (roll not modelled); never shown on par 3")
    ym, ym_rep = None, None
    if a.yardage_markers == "on":
        from fairway import yardage_markers as YM
        from fairway import pin_marker as PM
        from fairway import hole_map as _HM
        _hd = _HM.load(a.hole_data)
        ym = YM.build(_hd, TR.ground_point(cam, TARGET["centroid"], terrain)[:2], terrain, cam)
        YM.apply_image_anchors(ym, pre)
        avoid = []
        if pin_P is not None:
            _scr = frames[0].copy(); avoid.append(PM.draw(_scr, cam, pin_P, terrain, pin_yd, style=a.pin_style)["box"])
        lp = np.array(prim3["landing_px"]) if prim3 else None
        if lp is not None:   # floating IN BUNKER label removed; keep crater clear for yardage layout
            avoid.append((int(lp[0]) - 6, int(lp[1]) - 6, int(lp[0]) + 6, int(lp[1]) + 6))
        YM.layout(ym, avoid)
        ym_rep = [dict(key=m["key"], label=m["label"] + " " + m["desc"], yards=round(m["yards"], 1), hole_yd=m["hole_yd"], method=m["method"],
                       world_m=[round(float(v), 2) for v in m["world"]], ground_px=[round(float(v), 1) for v in m["px"]],
                       end_px=[round(float(v), 1) for v in m["end"]] if m.get("end") else None,
                       label_box_px=[int(v) for v in m["box"]], flyout=True,
                       visible="frames 0..impact (fade out over ~0.25 s into impact); gone after impact",
                       model_px=[round(v, 1) for v in m["model_px"]] if "model_px" in m else None,
                       image_anchor=m.get("image_anchor"),
                       image_minus_model_px=[round(float(m["px"][i] - m["model_px"][i]), 1) for i in (0, 1)] if "model_px" in m else None) for m in ym]
        log(f"yardage markers: {ym_rep}")
    summary = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), mode=a.mode, anchor_px=anchor,
        tee=a.tee, carry_target_m=round(cfg.carry_m, 1), label=C.HOLE_LABEL.format(yds=C.TEES[a.tee], tee=a.tee),
        video=dict(W=W, H=H, fps=fps, frames=len(frames)),
        tee_ball_px=[round(tee[0], 1), round(tee[1], 1)], impact_frame=impact, impact_time_s=round(impact / fps, 3),
        detections=[dict(frame=int(f), x=round(float(x), 1), y=round(float(y), 1)) for f, (x, y) in zip(fr, uv)],
        exit_top_frame=int(fr.max()),
        camera=dict(cfg=vars(cfg.camera), derived=cam.describe()),
        ball_model=vars(cfg.ball),
        auto=strip(auto), auto_straight=strip(straight), anchor=strip(anch) if anch else None,
        legacy=dict(hang_s=cfg.legacy_hang_s, landing_row=cfg.legacy_landing_row,
                    landing_px=[round(float(v), 1) for v in leg_land], landing_frame=leg_frame,
                    x_apex=round(float(legacy.x_apex), 1), t_apex=round(float(legacy.t_apex), 2)),
        auto_fit_residuals_px=np.round(path_auto(fr) - uv, 1).tolist(),
        shot_tracer=dict(frame_offset_ref_minus_st=off, offsets_sampled=offs, st_impact_frame=st_impact,
                         final_traced_st_frame=st_final, landing_ref_px=ST_LANDING,
                         last_growth_tip=st_tip_land, landing_frame_est=st_frame_land,
                         hang_s_est=round((st_frame_land - impact) / fps, 2) if st_frame_land else None,
                         reentry_tip=tips_desc[0].tolist() if len(tips_desc) else None,
                         ascending_tips=tips_asc.round(1).tolist(), descending_tips=tips_desc.round(1).tolist(),
                         tracked_points_to_st_ascending_line_px=asc_err),
        CORRECTION=("Ground truth: ball landed in the FRONT bunker immediately beyond the water hazard "
                    "(centroid %s, bbox %s px), NOT where Shot Tracer's line ends (495,343). Shot Tracer is reference only."
                    % (TARGET["centroid"], TARGET["bbox"])),
        terrain=terrain_rep, carry_constraint_m=carry_m, scene_orientation=orient_rep,
        lateral=lateral_report(cam, terrain, auto),
        auto_landing_yards_from_tee=round(auto["carry_yd"], 1), auto_landing_elev_ft=round(auto["landing_elev_ft"], 1),
        overlay=overlay, hazard=hz_rep, hole_map=hm_rep, scoreboard=sb_rep, pin_marker=pin_rep, yardage_markers=ym_rep, carry_hidden_until_frame=round(float(prim_land_frame), 2), target=TARGET, landing_vs_target=landing_vs_target,
        landing_vs_shot_tracer=landing, per_point_errors=err, sensitivity=sens,
        faces=faces_rep)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    log("wrote summary.json")

    # ---------- images ----------
    def draw_bunker(img, t_frame):
        if splash is None:
            return
        ts_ = (t_frame - prim3["landing_frame"]) / fps
        if ts_ >= 0:
            HZ.draw_lie(img, cam, np.array(prim3["landing_world_m"]), terrain, lie_state, label=False)  # lie text lives in scoreboard
            splash.draw(img, cam, ts_)

    def draw_ground(img, upto_frame=None, ring=True, tick=True):
        if not prim3:
            return
        ps = prim3["ps"]
        if upto_frame is not None:
            tq = (upto_frame - impact - prim3["impact_offset_frames"]) / fps
            ps = ps[prim3["ts"] <= tq]
        if len(ps) >= 2:
            GO.draw_shadow(img, cam, ps, terrain)
        if tick:
            GO.draw_ticks(img, ticks)
        if ring:
            GO.draw_landing_ring(img, cam, np.array(prim3["landing_world_m"]), terrain, (255, 255, 255))

    def draw_paths(img, which, upto=None, st=True):
        if st:
            R.polyline(img, st_asc, COL["st"], 3); R.polyline(img, st_desc, COL["st"], 3)
            cv2.drawMarker(img, (int(ST_LANDING[0]), int(ST_LANDING[1])), COL["st"], cv2.MARKER_TILTED_CROSS, 22, 3)
        if "legacy" in which:
            R.dashed(img, path_leg(np.arange(impact, leg_frame, 0.25)), COL["legacy"], 2, alpha=0.9)
            cv2.drawMarker(img, tuple(int(v) for v in leg_land), COL["legacy"], cv2.MARKER_TILTED_CROSS, 18, 2)
        if "auto" in which:
            R.dashed(img, path_auto(np.arange(fr.max(), auto["landing_frame"], 0.25)), COL["auto"], 3, alpha=0.95)
            R.polyline(img, path_auto(np.arange(impact, fr.max() + 0.1, 0.25)), COL["auto"], 1)
            GO.draw_shadow(img, cam, auto["ps"], terrain)
            GO.draw_landing_ring(img, cam, np.array(auto["landing_world_m"]), terrain, COL["auto"])
        if "straight" in which:
            R.dashed(img, path_str(np.arange(fr.max(), straight["landing_frame"], 0.25)), (255, 255, 255), 2, alpha=0.7)
            cv2.drawMarker(img, tuple(int(v) for v in straight["landing_px"]), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        if "anchor" in which and anch:
            R.dashed(img, path_anch(np.arange(fr.max(), anch["landing_frame"], 0.25)), COL["anchor"], 2, alpha=0.95)
            cv2.drawMarker(img, tuple(int(v) for v in anch["landing_px"]), COL["anchor"], cv2.MARKER_TILTED_CROSS, 18, 2)
        R.polyline(img, [tee] + [tuple(p) for p in uv], COL["track"], 3)
        for x, y in uv:
            cv2.circle(img, (int(x), int(y)), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 4, (0, 0, 0), 1, cv2.LINE_AA)

    base = frames[min(len(frames) - 1, int(auto["landing_frame"]))].copy()
    comp = base.copy()
    which = ["legacy", "straight", "auto"] + (["anchor"] if anch else [])
    GO.draw_ticks(comp, ticks)
    draw_paths(comp, which)
    draw_bunker(comp, prim3["landing_frame"] + 2 * fps if prim3 else 0)
    items = [("Our tracked points (frames %d-%d)" % (fr.min(), fr.max()), COL["track"], "solid"),
             ("New 3D auto (tilt %.0f deg fit): land" % auto["tilt_deg"] + " (%.0f,%.0f) f%.0f" % (*auto["landing_px"], auto["landing_frame"]), COL["auto"], "dash"),
             ("3D auto, straight (tilt=0): (%.0f,%.0f) f%.0f" % (*straight["landing_px"], straight["landing_frame"]), (255, 255, 255), "dash"),
             ("Legacy 2D mirrored parabola: (%.0f,%.0f) f%.0f" % (leg_land[0], leg_land[1], leg_frame), COL["legacy"], "dash")]
    if anch:
        items.append(("3D anchored @%s (tilt %.0f deg): (%.0f,%.0f)" % (a.landing, anch["tilt_deg"], *anch["landing_px"]), COL["anchor"], "dash"))
    items.append(("Shot Tracer red path (reference only), end (495,343)", COL["st"], "solid"))
    x0, y0, x1, y1 = TARGET["bbox"]
    cv2.rectangle(comp, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 255, 0), 2)
    cv2.putText(comp, "TARGET: front bunker", (x1 + 8, y1 + 4), R.FONT, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(comp, "TARGET: front bunker", (x1 + 8, y1 + 4), R.FONT, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    items.insert(1, ("  terrain=%s, carry=%s -> %.1f yd, elev %.1f ft" % (a.terrain, "none" if a.no_carry else "%.0f yd" % a.carry_yds, auto["carry_yd"], auto["landing_elev_ft"]), COL["auto"], "dot"))
    items.append(("TARGET (ground truth): front bunker past water", (0, 255, 0), "solid"))
    R.legend(comp, items, org=(700, 470), scale=0.5)
    R.put_label(comp, ["Hole 11", "Par 3", ("%.0f yds carry (%s)" % (a.carry_yds, a.tee) if not a.no_carry else "fit-only (%s)" % a.tee), "%d card" % C.TEES[a.tee]], (20, 40))
    cv2.putText(comp, "comparison (bg frame %d)" % int(auto["landing_frame"]), (20, 700), R.FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "comparison.png"), comp)
    zoom = comp[0:420, 250:650]
    cv2.imwrite(os.path.join(a.out, "comparison_zoom.png"), cv2.resize(zoom, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))

    prev = frames[impact - 30].copy()
    R.polyline(prev, [tee] + [tuple(p) for p in uv], COL["track"], 4)
    R.dashed(prev, prim_path(np.arange(fr.max(), prim_land_frame, 0.25)), (255, 255, 255), 3, alpha=0.8)
    draw_ground(prev)
    draw_bunker(prev, prim3["landing_frame"] + 2 * fps if prim3 else 0)
    if not prim3:
        cv2.circle(prev, tuple(int(v) for v in prim_land_px), 8, (255, 255, 255), 2, cv2.LINE_AA)
    R.put_label(prev, ["Hole 11", "Par 3", ("%.0f yds carry (%s)" % (a.carry_yds, a.tee) if not a.no_carry else "fit-only (%s)" % a.tee), "%d card" % C.TEES[a.tee]], (20, 40))
    cv2.putText(prev, "full path: solid = tracked, dashed = estimated (%s)" % ("anchored" if anch else a.mode),
                (20, 75), R.FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "preview_full_path.png"), prev)
    cv2.imwrite(os.path.join(a.out, "shot_tracer_final_frame.png"), st_final_bgr)
    if prim3:
        lf = min(len(frames) - 1, int(round(prim3["landing_frame"])) + 3)
        cl = frames[lf].copy()
        draw_ground(cl)
        R.dashed(cl, prim_path(np.arange(fr.max(), prim_land_frame, 0.25)), (255, 255, 255), 2, alpha=0.8)
        x0, y0, x1, y1 = TARGET["bbox"]
        cv2.rectangle(cl, (x0, y0), (x1, y1), (0, 255, 0), 1)
        cx, cy = int(TARGET["centroid"][0]), int(TARGET["centroid"][1])
        cv2.drawMarker(cl, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 8, 1)
        crop = cl[max(0, cy - 70):cy + 50, max(0, cx - 110):cx + 110]
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        labs = ["frame %d   ring = landing (%.1f, %.1f) on sloped ground" % (lf, *prim3["landing_px"]),
                "green box/cross = front bunker, centre (%.1f, %.0f)" % TARGET["centroid"]]
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 62), (0, 0, 0), -1)
        for k, lab in enumerate(labs):
            cv2.putText(crop, lab, (10, 24 + 26 * k), R.FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, "landing_closeup.png"), crop)
        if splash is not None:
            for name, dt_s, cap in (("bunker_splash_closeup.png", 0.30,
                                         "sand splash (t = +%.2fs, realistic)" % 0.30),
                                    ("bunker_lie_closeup.png", 1.5, "after splash: " + lie_state)):
                tf = prim3["landing_frame"] + dt_s * fps
                im2 = frames[min(len(frames) - 1, int(round(tf)))].copy()
                draw_ground(im2, ring=True, tick=False)
                draw_bunker(im2, tf)
                cc = im2[max(0, cy - 60):cy + 40, max(0, cx - 90):cx + 90]
                cc = cv2.resize(cc, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
                cv2.rectangle(cc, (0, 0), (cc.shape[1], 36), (0, 0, 0), -1)
                cv2.putText(cc, "frame %.0f  %s  landing (%.1f, %.1f)" % (tf, cap, *prim3["landing_px"]),
                            (10, 25), R.FONT, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(os.path.join(a.out, name), cc)

    if a.no_video:
        if faces_rt is not None:
            faces_rt.begin_recording(video_path=a.video)
            # still walk a coarse face pass for crediting even without video out
            for t in range(0, min(len(frames), impact + 1), max(1, a.face_stride)):
                faces_rt.on_frame(frames[t], t)
            credited = faces_rt.credit_impact(impact)
            faces_rt.end_recording(video_path=a.video)
            faces_rep = dict(enabled=True, credited_golfer_id=credited,
                             session_id=faces_rt.session.session_id,
                             golfers=len(faces_rt.session.golfers),
                             models_available=faces_rt.face_id.available)
            with open(os.path.join(a.out, "summary.json"), "w") as fh:
                summary["faces"] = faces_rep
                json.dump(summary, fh, indent=1, default=float)
            log("faces credited (no-video): %s" % credited)
        log("done (no video)"); return
    # ---------- videos ----------
    log("rendering videos")
    if faces_rt is not None:
        faces_rt.begin_recording(video_path=a.video)
    four = cv2.VideoWriter_fourcc(*"mp4v")
    WV = W  # map is an inset; output stays the camera frame size
    vt = cv2.VideoWriter(os.path.join(a.out, "traced_raw.mp4"), four, fps, (WV, H))
    def map_panel(t):
        pn = hmap.base.copy()
        if t > impact:
            P_, n_ = hm_pathfn(t)
            hmap.draw_flight(pn, P_, n_, current=t < prim3["landing_frame"])
            if t >= prim3["landing_frame"]:
                st_ = "IN BUNKER - %s" % lie_state if lie_state else None
                hmap.draw_landing(pn, P_[-1], st_, splash_t=(t - prim3["landing_frame"]) / fps, carry_yd=prim3.get("carry_yd", a.carry_yds))
        return pn
    vd = cv2.VideoWriter(os.path.join(a.out, "traced_debug_raw.mp4"), four, fps, (W, H))
    est_frames = np.arange(fr.max(), prim_land_frame, 0.25)
    est_path = prim_path(est_frames)
    for t, im in enumerate(frames):
        out = im.copy(); dbg = im.copy()
        if pin_P is not None:
            # hard cut at detected impact (find_tee_and_impact): fully on before, gone from impact on
            if t < impact:
                PM.draw(out, cam, pin_P, terrain, pin_yd, style=a.pin_style)
        if ym:
            # show until impact; fade out over ~0.25 s ending at impact; never again after
            fade_n = max(1, int(round(0.25 * fps)))
            if t < impact - fade_n:
                YM.draw(out, cam, terrain, ym)
            elif t < impact:
                YM.draw(out, cam, terrain, ym, alpha=max(0.0, (impact - t) / fade_n))
        if t > impact:
            draw_ground(out, upto_frame=t, ring=False, tick=False)
            trk = [tee] + [tuple(p) for f, p in zip(fr, uv) if f <= t]
            R.polyline(out, trk, COL["track"], 4)
            if t > fr.max():
                k = est_frames <= t
                R.dashed(out, est_path[k], (255, 255, 255), 3, alpha=0.6)
            if t >= prim_land_frame:
                draw_bunker(out, t)
                if prim3:
                    GO.draw_landing_ring(out, cam, np.array(prim3["landing_world_m"]), terrain, (255, 255, 255))
                else:
                    cv2.circle(out, tuple(int(v) for v in prim_land_px), 8, (255, 255, 255), 2, cv2.LINE_AA)
        if rs_sb:
            lr = SB.lie_label(hz_rep.get("primary", {}).get("hazard"), lie_state) if (t >= prim_land_frame and lie_state) else None
            SB.draw(out, rs_sb, SB.strokes_at(rs_sb, t, impact), show_carry=t >= prim_land_frame, lie_read=lr, ball_landed=t >= prim_land_frame)
        else:
            R.put_label(out, ["Hole 11", "Par 3"] + ([("%.0f yds carry (%s)" % (a.carry_yds, a.tee) if not a.no_carry else "fit-only (%s)" % a.tee)] if t >= prim_land_frame else []) + ["%d card" % C.TEES[a.tee]], (20, 40))
        if faces_rt is not None:
            gid = faces_rt.on_frame(im, t)
            # player graphic only when recognized; unknown -> nothing (recording continues)
            if gid and not rs_sb:
                faces_rt.overlay(out, org=(16, 14))
            elif gid and rs_sb:
                # keep scoreboard; put a compact chip just under it
                faces_rt.overlay(out, org=(16, 14), below_scoreboard=True)
                g = faces_rt.session.golfer(gid)
                if g is not None and t < impact:
                    rs_sb.player = g.display_name()
        # debug
        d = tracker.debug.get(t)
        state = "PRE-IMPACT" if t < impact else ("IMPACT" if t == impact else "")
        rr = next((r for r in rows if r["frame"] == t), None)
        if rr:
            state = rr["state"] if t != impact else "IMPACT"
        if d:
            if d["window"] is not None:
                x0, y0, x1, y1 = [int(v) for v in d["window"]]
                cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 255, 255), 1)
            if d["pred"] is not None:
                cv2.drawMarker(dbg, (int(d["pred"][0]), int(d["pred"][1])), (255, 0, 255), cv2.MARKER_CROSS, 16, 1)
            for cd in d["cands"]:
                cv2.circle(dbg, (int(cd.x), int(cd.y)), 7, COL["cand"], 1)
        p = by_frame.get(t)
        if p is not None and p.state == DETECTED:
            cv2.circle(dbg, (int(p.x), int(p.y)), 10, (0, 255, 0), 2)
        for hzd in hazards:
            cv2.polylines(dbg, [np.round(hzd.poly_px).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
        if t > fr.max():
            draw_paths(dbg, which, st=True)
            draw_bunker(dbg, t)
            q = prim_path([t])[0]
            if np.isfinite(q).all():
                cv2.drawMarker(dbg, (int(q[0]), int(q[1])), (255, 255, 255), cv2.MARKER_DIAMOND, 12, 2)
        info = "f%d t=%.2fs %s" % (t, t / fps, state)
        if rr:
            info += " conf=%.2f" % rr["confidence"]
        cv2.putText(dbg, info, (20, 700), R.FONT, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(dbg, info, (20, 700), R.FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if hmap:
            from fairway.hole_map import composite_inset
            composite_inset(out, map_panel(t), hm_org, alpha=0.90)
        vt.write(out); vd.write(dbg)
    if faces_rt is not None:
        credited = faces_rt.credit_impact(impact)
        faces_rt.end_recording(video_path=os.path.join(a.out, "traced.mp4"))
        faces_rep = dict(enabled=True, credited_golfer_id=credited,
                         session_id=faces_rt.session.session_id,
                         golfers=len(faces_rt.session.golfers),
                         models_available=faces_rt.face_id.available,
                         last_face_frame=faces_rt.tracker.last_frame,
                         last_face_score=faces_rt.tracker.last_score,
                         cosine_threshold=faces_rt.face_id.cosine_threshold)
        with open(os.path.join(a.out, "summary.json"), "w") as fh:
            summary["faces"] = faces_rep
            json.dump(summary, fh, indent=1, default=float)
        log("faces credited: %s" % credited)
    # ---------- post-shot flyover (hard cut after splash / end of kept main clip) ----------
    fly_rep = None
    n_main = len(frames)
    splash_end = int(hz_rep.get("splash", {}).get("end_frame", n_main)) if hz_rep else n_main
    if a.flyover == "on" and prim3 is not None:
        from fairway import flyover as FO
        from fairway import hole_map as _HM
        cut = FO.trigger_frame(prim3["landing_frame"], splash_end, n_main, fps)
        # Main clip already fully written; flyover appends after it (hard cut at end of main).
        # If splash ends before clip end we still keep the rest of the main clip, then cut.
        _hd = _HM.load(a.hole_data)
        # rot from hole map alignment (same as inset)
        rot_deg = (hm_rep or {}).get("world_to_map_rotation_deg", 6.47)
        scene = FO.FlyoverScene(_hd, terrain, rot_deg, prim3["ps"], prim3["landing_world_m"])
        kind = str((hz_rep or {}).get("primary", {}).get("kind", "")).lower()
        if kind == "bunker" or (lie_state and "buried" in lie_state):
            lie_txt = "IN BUNKER"
        else:
            lie_txt = (lie_state or "LANDED").upper()
        fcfg = FO.FlyoverConfig(secs=float(a.flyover_secs), hold_secs=float(a.flyover_hold_secs),
                                fps=fps, W=WV, H=H, hole=a.sb_hole, par=a.sb_par,
                                card_yd=int(C.TEES[a.tee]), carry_yd=float(prim3.get("carry_yd", a.carry_yds)),
                                lie_text=lie_txt)
        def _sb_overlay(im):
            if not rs_sb:
                return
            lr = SB.lie_label(hz_rep.get("primary", {}).get("hazard"), lie_state) if lie_state else None
            SB.draw(im, rs_sb, SB.strokes_at(rs_sb, n_main - 1, impact),
                    show_carry=True, lie_read=lr, ball_landed=True)
        fres = FO.render(scene, fcfg, scoreboard_draw=_sb_overlay)
        for fr in fres.frames:
            vt.write(fr)
            # debug: same flyover frame with a tag
            dbg = fr.copy()
            cv2.putText(dbg, "FLYOVER (stylized 3D — not imagery)", (20, H - 20),
                        R.FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(dbg, "FLYOVER (stylized 3D — not imagery)", (20, H - 20),
                        R.FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            vd.write(dbg)
        fly_rep = dict(enabled=True, trigger="hard cut after main clip (post splash)",
                       main_frames=n_main, splash_end_frame=splash_end,
                       suggested_cut_frame=cut, appended_frames=len(fres.frames),
                       move_frames=fres.n_move, hold_frames=fres.n_hold,
                       move_secs=fcfg.secs, hold_secs=fcfg.hold_secs,
                       total_secs=round(len(fres.frames) / fps, 2))
        fly_rep.update({k: v for k, v in fres.start_meta.items() if k not in fly_rep})
        # write contact sheet + final still
        idxs = [0, int(0.2 * fres.n_move), int(0.4 * fres.n_move), int(0.6 * fres.n_move),
                int(0.75 * fres.n_move), int(0.9 * fres.n_move), fres.n_move - 1, len(fres.frames) - 1]
        tiles = []
        for j, ii in enumerate(idxs):
            ii = max(0, min(len(fres.frames) - 1, ii))
            tile = fres.frames[ii].copy()
            tile = cv2.resize(tile, (320, 180))
            tag = "hold" if ii >= fres.n_move else ("f%d" % ii)
            cv2.putText(tile, tag, (8, 20), R.FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(tile, tag, (8, 20), R.FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        # 2x4
        while len(tiles) < 8:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
        cv2.imwrite(os.path.join(a.out, "flyover_contact_sheet.png"), sheet)
        cv2.imwrite(os.path.join(a.out, "flyover_final_hold.png"), fres.frames[-1])
        log("flyover: %s" % {k: fly_rep[k] for k in ("appended_frames", "move_secs", "hold_secs", "total_secs")})
    else:
        fly_rep = dict(enabled=False)

    vt.release(); vd.release()
    # persist flyover into summary if already written — rewrite patch
    try:
        import json as _json
        _sp = os.path.join(a.out, "summary.json")
        if os.path.exists(_sp):
            with open(_sp) as fh:
                _sum = _json.load(fh)
            _sum["flyover"] = fly_rep
            with open(_sp, "w") as fh:
                _json.dump(_sum, fh, indent=1)
    except Exception as e:
        log("flyover summary patch failed: %s" % e)

    # re-encode to H.264; pad audio with silence so it covers flyover (no jarring loop)
    total_frames = n_main + (fly_rep.get("appended_frames") or 0)
    total_dur = total_frames / float(fps)
    for name in ("traced", "traced_debug"):
        raw = os.path.join(a.out, name + "_raw.mp4"); dst = os.path.join(a.out, name + ".mp4")
        if name == "traced":
            # apad extends audio with silence; -t clamps to full video length
            cmd = (f"ffmpeg -y -loglevel error -i '{raw}' -i '{a.video}' "
                   f"-filter_complex '[1:a]apad=whole_dur={total_dur:.3f}[a]' "
                   f"-map 0:v:0 -map '[a]' -c:v libx264 -profile:v high -pix_fmt yuv420p -crf 20 "
                   f"-c:a aac -b:a 128k -t {total_dur:.3f} -movflags +faststart '{dst}'")
        else:
            cmd = (f"ffmpeg -y -loglevel error -i '{raw}' -c:v libx264 -profile:v high "
                   f"-pix_fmt yuv420p -crf 20 -an -movflags +faststart '{dst}'")
        if os.system(cmd) == 0:
            os.remove(raw)
        else:
            # fallback without audio filter
            if os.system(f"ffmpeg -y -loglevel error -i '{raw}' -c:v libx264 -profile:v high -pix_fmt yuv420p -crf 20 -movflags +faststart '{dst}'") == 0:
                os.remove(raw)
            else:
                os.replace(raw, dst)
    if hmap:
        cv2.imwrite(os.path.join(a.out, "hole_map.png"), map_panel(len(frames) - 1))
    log("done")


if __name__ == "__main__":
    main()
