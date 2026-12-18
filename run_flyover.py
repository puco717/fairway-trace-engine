#!/usr/bin/env python3
"""Standalone stylized hole flyover / pre-shot hole preview for hole 11.

  .venv/bin/python run_flyover.py --mode preview --out output/hole_preview_hole11_20261106
  .venv/bin/python run_flyover.py --mode whole_hole   # shot flyover with ball trace (not default)
"""
import argparse, json, os, sys, time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as Rmain
from fairway import config as C
from fairway.config import Config
from fairway.tracker import BallTracker, find_tee_and_impact, DETECTED
from fairway.trajectory3d import Fit3D
from fairway import terrain as TR
from fairway import hazards as HZ
from fairway import hole_map as HM
from fairway import flyover as FO
from fairway import pin_marker as PM
from fairway.scene_orient import measure_leans, fit_pitch_roll


def _encode(frames, fps, dst, lg):
    raw = dst + ".raw.mp4"
    four = cv2.VideoWriter_fourcc(*"mp4v")
    H, W = frames[0].shape[:2]
    vw = cv2.VideoWriter(raw, four, fps, (W, H))
    for fr_ in frames:
        vw.write(fr_)
    vw.release()
    dur = len(frames) / float(fps)
    cmd = (f"ffmpeg -y -loglevel error -i '{raw}' -f lavfi -i anullsrc=r=48000:cl=stereo "
           f"-c:v libx264 -profile:v high -pix_fmt yuv420p -crf 20 "
           f"-c:a aac -b:a 128k -shortest -t {dur:.3f} -movflags +faststart '{dst}'")
    if os.system(cmd) == 0:
        os.remove(raw)
    else:
        os.replace(raw, dst)
    lg("wrote %s (%d bytes)" % (dst, os.path.getsize(dst)))
    return dur


def main():
    ap = argparse.ArgumentParser(description="Standalone hole preview / flyover (stylized 3D)")
    ap.add_argument("--mode", default="preview", choices=["preview", "whole_hole", "post_shot"],
                    help="preview = pre-shot hole preview (default); whole_hole/post_shot keep ball trace")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=C.VIDEO)
    ap.add_argument("--tee", default="Blue", choices=sorted(C.TEES))
    ap.add_argument("--carry-yds", type=float, default=148.0)
    ap.add_argument("--hole-data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                        "data", "holes", "horseshoe_bend_11.json"))
    ap.add_argument("--secs", type=float, default=None)
    ap.add_argument("--hold-secs", type=float, default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = ("output/hole_preview_hole11_20261106" if a.mode == "preview"
                 else "output/flyover_hole11_20261106")
    if a.secs is None:
        a.secs = 9.5 if a.mode == "preview" else 10.0
    if a.hold_secs is None:
        a.hold_secs = 2.5 if a.mode == "preview" else 2.0

    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "run.log")
    log_fh = open(log_path, "w")

    def lg(msg):
        line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
        print(line, flush=True); log_fh.write(line + "\n"); log_fh.flush()

    cfg = Config(tee=a.tee, carry_yds=a.carry_yds)
    # Need frame size + terrain; load video (preview skips ball track)
    lg("loading video (%s mode)" % a.mode)
    frames, fps = Rmain.load_video(a.video)
    H, W = frames[0].shape[:2]
    gray = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    tee_px, impact = find_tee_and_impact(gray, cfg.tracker)
    lg("tee %s impact %d (%.2fs)" % (tee_px, impact, impact / fps))

    terrain, hz, terrain_rep = TR.fit_slope(lambda h: Rmain.make_cam(cfg, tee_px, W, H, horizon_row=h))
    cfg.camera.horizon_row = hz
    lg("slope terrain horizon %.1f %s" % (hz, terrain.describe()))
    orient = [fit_pitch_roll(measure_leans(frames[k]), W, Rmain.make_cam(cfg, tee_px, W, H).f)
              for k in (30, 100, 150, 200)]
    cfg.camera.roll_deg = float(np.mean([o["roll_deg"] for o in orient]))
    Rmain._AIM["terrain"] = terrain
    cam = Rmain.make_cam(cfg, tee_px, W, H)

    hd = HM.load(a.hole_data)
    hmap = HM.HoleMap(hd, size=(220, 400), header_h=48)
    Pt = TR.ground_point(cam, Rmain.TARGET["centroid"], terrain)
    rot = hmap.align(Pt[:2])
    pin_P, _, pin_yd = PM.pin_world(hd, Pt[:2], terrain)

    auto = None
    land3 = None
    lie_txt = None
    ball_ps = None
    if a.mode != "preview":
        from fairway.detector import BallDetector
        det = BallDetector(gray, cfg.detector)
        tracker = BallTracker(det, cfg.tracker, H, W)
        pts = tracker.track(impact, tee_px, len(frames) - 1)
        D = [p for p in pts if p.state == DETECTED]
        fr = np.array([p.frame for p in D], float)
        uv = np.array([(p.x, p.y) for p in D])
        lg("tracked %d detections" % len(D))
        fit = Fit3D(cam, cfg.ball, fps, impact, cfg.carry_m, cfg.carry_weight_px_per_m, terrain=terrain)
        lg("fitting 3D auto model")
        auto = fit.fit(fr, uv, fit_tilt=True)
        land3 = np.array(auto["landing_world_m"])
        ball_ps = auto["ps"]
        pre = np.median(np.stack(frames[max(0, impact - 200):impact - 10:20]), 0).astype(np.uint8)
        sand = HZ.segment_sand(pre, (455, 350, 555, 400), seed_px=Rmain.TARGET["centroid"])
        hazards = []
        if sand is not None:
            h = HZ.Hazard("front bunker", "bunker", sand, source="sand seg")
            h.map_to_terrain(cam, terrain)
            hazards.append(h)
        desc = HZ.descent_angle_deg(auto["ps"], terrain)
        ev = HZ.evaluate(hazards, auto["landing_px"], land3, desc) if hazards else dict(lie="buried lie", kind="bunker")
        lie_state = ev.get("lie") or "buried lie"
        lie_txt = "IN BUNKER" if (ev.get("kind") == "bunker" or "buried" in (lie_state or "")) else (lie_state or "LANDED").upper()
        lg("landing px %s carry %.1f yd lie %s" % (
            [round(v, 1) for v in auto["landing_px"]], auto["carry_yd"], lie_txt))
    else:
        lg("preview mode: skipping ball track / landing (hole yardages only)")

    scene = FO.FlyoverScene(hd, terrain, rot, world_ball_ps=ball_ps, landing_world=land3, pin_world=pin_P)
    is_preview = a.mode == "preview"
    fcfg = FO.FlyoverConfig(
        secs=float(a.secs), hold_secs=float(a.hold_secs), fps=fps, W=1280, H=720,
        hole=11, par=3, card_yd=int(C.TEES[a.tee]),
        carry_yd=float(auto["carry_yd"]) if auto else 0.0,
        lie_text=lie_txt or "",
        player="PLAYER", mode=a.mode,
        show_legend=not is_preview,
        show_scorebug=False,
        show_yardage_callouts=True,
        show_trace=not is_preview,
        show_landing=not is_preview,
    )
    lg("rendering %s (%.1fs move + %.1fs hold)" % (a.mode, fcfg.secs, fcfg.hold_secs))
    t0 = time.time()
    fres = FO.render(scene, fcfg)
    lg("rendered %d frames in %.1fs" % (len(fres.frames), time.time() - t0))

    out_name = ("Fairway_Trace_hole11_preview_20261106.mp4" if is_preview
                else "Fairway_Trace_hole11_flyover_20261106.mp4")
    dst = os.path.join(a.out, out_name)
    dur = _encode(fres.frames, fps, dst, lg)

    idxs = [0, int(0.14 * fres.n_move), int(0.28 * fres.n_move), int(0.42 * fres.n_move),
            int(0.56 * fres.n_move), int(0.72 * fres.n_move), fres.n_move - 1, len(fres.frames) - 1]
    tiles = []
    for ii in idxs:
        ii = max(0, min(len(fres.frames) - 1, ii))
        tile = cv2.resize(fres.frames[ii], (320, 180))
        tag = "HOLD" if ii >= fres.n_move else ("f%d" % ii)
        cv2.putText(tile, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tile, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    sheet_name = "preview_contact_sheet.png" if is_preview else "flyover_contact_sheet.png"
    hold_name = "preview_final_hold.png" if is_preview else "flyover_final_hold.png"
    cv2.imwrite(os.path.join(a.out, sheet_name), sheet)
    cv2.imwrite(os.path.join(a.out, hold_name), fres.frames[-1])

    bunk = fres.start_meta.get("bunker_visibility") or []
    for b in bunk:
        lg("bunker[%d] visible=%s px=%s bgr=%s reason=%s" % (
            b.get("index"), b.get("visible"), b.get("px"), b.get("bgr_mean"), b.get("reason")))

    summary = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        kind="pre_shot_hole_preview" if is_preview else "standalone_%s_flyover" % a.mode,
        style="stylized 3D from ariad hole-11 map + slope terrain (NOT real imagery)",
        mode=a.mode,
        video=dict(path=os.path.abspath(dst), W=1280, H=720, fps=fps, frames=len(fres.frames),
                   duration_s=round(dur, 2), move_secs=fcfg.secs, hold_secs=fcfg.hold_secs),
        camera=fres.start_meta.get("camera"),
        overlays=dict(
            hole_badge=True,
            yardage_callouts=["128 YDS water", "144 YDS front bunker", "151 YDS green front", "168 YDS green center"]
            if is_preview else ["128 YDS", "144 YDS"],
            ball_trace=False if is_preview else True,
            landing_marker=False if is_preview else True,
            player_legend=False if is_preview else True,
            score_bug=False,
            drive_display=False,
        ),
        bunker_visibility=bunk,
        rot_deg=round(float(rot), 2), pin_yd=round(float(pin_yd), 1),
        notes=("Pre-shot hole preview only: no ball flight, no landing label, no score bug. "
               "Silent AAC. Main shot clip unchanged; in-clip post-shot flyover remains default off."
               if is_preview else
               "Ball path fully drawn from frame 0. In-clip flyover remains default off."),
    )
    if auto is not None:
        summary["trajectory"] = dict(
            carry_yd=round(float(auto["carry_yd"]), 1),
            landing_world_m=[round(float(v), 2) for v in land3],
            landing_px=[round(float(v), 1) for v in auto["landing_px"]],
            apex_m=round(float(auto["apex_m"]), 1),
            tilt_deg=round(float(auto["tilt_deg"]), 1),
            hang_s=round(float(auto["hang_s"]), 2),
        )
        summary["lie"] = lie_txt
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    lg("done")
    log_fh.close()


if __name__ == "__main__":
    main()
