# Fairway Trace: shot-tracer prototype

Python 3, OpenCV and numpy. The core modules (`fairway/*.py`) use no scipy so they can be ported to iOS.


## Planned Features & Roadmap

### Core Shot Tracking
- Real-time ball shot tracer with trajectory estimation when the ball leaves view so tracking never loses the shot
- Distance readout displayed on the tracer
- Customizable tracer appearance (color, thickness, full arc vs. short tail following the ball)
- Optional putt tracer toggle (on/off)
- Voice-called club displayed as an on-screen infographic
- Distance to the hole shown on the infographic (yards on the fairway, feet on the green like TV broadcasts)
- Voice-commanded mulligan to remove the previous shot
- End-of-clip piece (such as a slow-motion replay or shot summary card)
- Virtual target game mode (on-fairway target circle that triggers a celebration on landing)
- 720p baseline — all core tracking and overlays must work reliably at 720p
- Optional paid cosmetic add-ons: tracer graphics (e.g., train, gopher), ball skins (e.g., beach ball, basketball swapping to tracer after impact), club skins (e.g., fish, fishing pole), and cup celebrations (e.g., explosion, fireworks)

### Hole Overview & Course Data
- Satellite / Google-Maps-style hole overview showing landing position
- Hole information including bunkers and key distances
- Yardage lines across the fairway at 200, 250, and 300 yards from the tee
- Phone GPS tracking
- Green contour overlay from a fixed camera at the edge of the green
- Putt line visualization comparing the golfer's lined-up path vs. estimated break (live preferred, post-round editing acceptable)
- Wind direction and speed overlay

### Players & Scoring
- Opening-round player detection with TV-style player name overlays
- Zero-manual-entry score tracking (identifies players, counts shots, tracks par)
- Fairways hit and greens in regulation (GIR) tracking
- Handicap calculator built from tracked rounds
- Group leaderboard
- Closest-to-the-pin contest mode

### Recording, Streaming & Broadcast Studio
- Per-shot or full-round recording with cloud storage
- Live streaming support
- Optional low-cost Wi-Fi/Bluetooth external camera alternative to save phone battery and reduce heat
- AI announcer studio turning recorded rounds into shareable TV-style matches with banners and Golf Channel-style commentary
- Per-shot clips stitched automatically into a single broadcast-style video in the cloud
- Auto-trim setting (5 seconds before and after each shot)
- Personal profiles with custom celebration triggers (e.g., drives over 270 yards)
- Practice range mode measuring carry distance
- Shareable round card (scorecard, best shots, highlights)
- Optional paid final-video edit effects (e.g., crowd/fans, billboards)

### USGA Rules
- Quick mid-round USGA rules lookup (e.g., ball in water hazard — immediate relief options)

### Setup & UX
- Intuitive, no-manual-needed experience
- Phone mounted on a stand behind the golfer (hands-free)
- Camera placement guidance: ideally ~15 feet behind at chest height, while still working as close as 6 feet
- Automatic camera-to-ball distance estimation (from ball size in frame and GPS) — never ask the user
- Minimal touch interaction during play (only when needed, such as club call or mulligan)

### Delivery & Add-Ons
- iPhone prototyping and on-device testing first
- App Store launch on iPhone first, followed by Android
- Optional paid add-ons: UI skins (selectable app themes), tracer graphics, ball skins, club skins, cup celebrations, and final-video edits

### Out of Scope / Removed
- Club head speed and ball speed (removed — not feasible at 720p)
- Shot of the week / Best shot of the day (removed)

---

```
python -m venv .venv && .venv/bin/pip install opencv-python-headless numpy
.venv/bin/python run.py                          # AUTOMATIC (no tap), Blue tee, primary result -> output/
.venv/bin/python run.py --landing 495,343 --out output/anchor --no-sensitivity   # optional tap anchor
.venv/bin/python run.py --mode legacy --out output/legacy --no-sensitivity       # old 2D model
```
Flags: `--tee Blue` (default; only Blue = 165 yds is configured), `--landing x,y`, `--mode auto|legacy`,
`--video`, `--out`, `--no-sensitivity`, `--no-video`.

## Modules
| file | role |
|---|---|
| `fairway/config.py` | paths, tees, camera / ball / detector / tracker parameters |
| `fairway/detector.py` | classical detector: min(|I_t-I_t-1|,|I_t-I_t-2|) AND diff vs. pre-swing median; big moving blobs (golfer, club) masked; area/aspect (streak) gates |
| `fairway/tracker.py` | tee-ball + impact detection (the bright blob that vanishes for good), motion-gated tracker with decaying-velocity prediction, must-rise gate, and size/contrast-collapse rejection. States are DETECTED, PREDICTED, LANDED and EXITED, with decaying confidence |
| `fairway/camera.py` | pinhole camera: f from the hfov, pitch from the horizon row, position from the tee pixel ray plus camera height. Lateral offset only defines the target-line heading |
| `fairway/trajectory3d.py` | RK4 ballistic model (gravity, quadratic drag, backspin lift, spin-axis tilt), numpy Levenberg-Marquardt fit of v0, elevation, heading, impact sub-frame offset (and tilt), with a carry constraint (150.9 m). Also includes `Legacy2D`, the old mirrored image parabola |
| `fairway/shottracer.py` | analysis only: frame alignment to the Shot Tracer render, plus extraction of its red line by red-pixel masking (static polyline plus time-stamped growth tips) |
| `fairway/renderer.py` | solid/dashed polylines, legend, label with drawn middle dot |
| `run.py` | pipeline, CSV/JSON, images, videos, sensitivity sweep |

## Modes
* **auto** (default): fits v0, elevation, heading, impact offset and spin-axis tilt (curvature) to the tracked
  pixels, using a weak straight-shot prior (`Fit3D.tilt_prior`, 0.2 px/deg) and the carry constraint. No tap.
  The summary also reports `auto_straight` (tilt fixed at 0).
* **--landing x,y**: adds the tapped pixel as a residual and frees the tilt.
* **legacy**: image parabola with x linear in t (from the late sky points), and y through the tee and row 360 at a
  hand-set 5.5 s hang. Kept only for comparison.

## Outputs (`output/`)
`traced.mp4`, `traced_debug.mp4`, `preview_full_path.png`, `comparison.png` (+ `comparison_zoom.png`),
`shot_tracer_final_frame.png`, `track_log.csv`, `summary.json`. Anchor and legacy runs go to `output/anchor/` and `output/legacy/`.

## CORRECTION: ground truth is the FRONT bunker
Ground truth: the ball landed in the **front bunker, the white sand immediately beyond the water hazard**. It did not land where
Shot Tracer's line ends (495,343). Shot Tracer's line is shown for reference only.
How it was found: on frame 0, an HSV mask (S<60, V>170) picks out the sand. The water band shows up as a dark strip from y 388 to 414
(x 389-705). The first sand blob above that strip is bbox **x 480-527, y 366-382**, centroid **(506.5, 375.0)**. At the
820 px preview scale that is about (324,240). The paler sand farther back, around (490,357), and Shot Tracer's endpoint are both behind it.

## Current results (iPhone 15 Plus: hfov 67.4 deg, camera height 1.5 m, horizon row 330)
* HFOV: Apple lists the main camera as 26 mm-equivalent (support.apple.com/en-us/111831). The 4:3 full-frame-diagonal
  equivalent width is 34.6 mm, so HFOV = 2*atan(17.3/26) = 67.4 deg. 16:9 video crops the top and bottom of the sensor, not the sides.
  pixelcraft.photo.blog (2023-06-16) gives 69 deg H for the same 26 mm lens. The extra crop from video stabilization has no
  sourced figure, so it is not modelled; the sensitivity sweep covers 60-72 deg.
* AUTO (no tap) lands at (499,339), frame 377.5 (12.58 s), hang 5.32 s. That is 36.5 px from the front-bunker centroid: x is
  inside the bunker's range but 27 px above its top edge, so it is not inside the bunker. It is 5.5 px from Shot Tracer's endpoint.
  It reaches the bunker's column only through a fitted spin-axis tilt of about 37 deg (a strong fade). That tilt is weakly
  observable from 0.73 s of track. A straight 3D fit lands at (347,340), 163 px from the target.
* Legacy lands at (378,360), 130 px from the target. Shot Tracer's endpoint is 34 px from the target (11 px left, 32 px above).
* The landing row (about 339) is set almost entirely by flat ground plus 150.9 m carry plus the horizon row. An anchored fit at
  the bunker centroid still lands at y=339 (35.7 px off), so reaching y=375 needs a lower horizon row (around 360-365) or a
  shorter carry to the front bunker, i.e. it needs a measurement, not tuning.

## Re-run with the 148 yd carry (2026-11-04, current `output/`; the earlier 165 yd run is in `output/run_165yd/`)
The carry constraint is now 135.3 m (148 yd), the measured distance from the Blue tee to the centre of the front bunker
(source: the ariad.golf hole-11 map). Use `--carry-yds` to change it; the default is 148. The camera is unchanged
(iPhone 15 Plus, 1.5 m, 67.4°, horizon row 330). Nothing else was tuned.
* AUTO lands at (490,340), frame 366 (12.20 s), hang 4.93 s. That is 38.2 px from the front-bunker centroid (16 px left, 35 px above),
  so it is not inside the bunker. Shot Tracer's hang time is 5.33 s.
* The fitted spin-axis tilt sits at its 40° limit, which means the fit wants even more curve than it is allowed. The shot shape
  (102.9 mph, 26.2° launch, apex about 26 yd / 78 ft, curves about 26 yd right) is therefore loosely constrained.
* Yardage: the flat-ground camera model cannot give yardage here. It puts the bunker at about 29 yd. Instead, an empirical row
  model fitted to the bunker's front, centre and back is used: yd = 40759/(row-99.6). It predicts row 414 = 129.6 yd, close to
  the ~128 yd water carry, which is an independent check. Near the bunker that is about 0.54 yd per px downrange and 0.154 yd per px
  across. Details are in `summary.json` under `calibration_148yd`.

## Terrain slope model (`fairway/terrain.py`, `--terrain flat|slope`, default slope)
A piecewise-linear ground profile z(d) along the target line, with knots at the tee (0), the water low point (128 yd), the green (168 yd) and flat beyond.
- Fitted to the 4 row anchors (414→128, 382→144, 375→148, 366→153 yd, column 506.5).
- **3 free parameters:** horizon row, z_water, z_green. A soft prior of z_green ≈ −20 ft is applied.
- **Joint horizon fit:** 330 → 297.8 (pitch 3.7° down). Row residuals are under 0.4 px.
- **Degeneracy:** without the prior, horizon and heights are degenerate (horizon runs to its bound). With the horizon fixed at 330 the fit gives z_green −2.8 ft; at 345 it gives +5 ft.
- The anchors only pin the shape of the bank (about a 23 ft rise from water to bunker). The fitted water depth of −43 ft is not physically checked.
- Used for the ballistic ground intersection (`simulate(..., terrain=)`) and for px↔yd (`pixel_yards`). `--no-carry` gives a fit-only run.

Results (slope):
- **carry 148:** lands at (473.1, 375.0), 33.4 px left of the bunker centroid, outside the bbox. 148.1 yd, −31.6 ft.
- **fit-only:** lands at (459.4, 344.1), 56.4 px off. 170.0 yd, −20.0 ft (green level, long).

Previous flat-ground 148 yd outputs are in `output/run_148yd_flat/`.

## Lateral-aim fix (148 yd, slope)
v1 landed 33.4 px (~5.3 yd) left of the bunker centroid. I diagnosed this with `diag_lateral.py`; the v1 outputs are kept in `output/run_148yd_slope_v1/`.

1. **Launch azimuth: fitted, not fixed.** The "target line" was the camera→tee line, at −10.36° (lateral_offset 0). It is now tee→bunker ground point, at −7.85°. This changes the reported heading only, not the physics.
2. **Yaw is a gauge freedom.** The world frame is camera-aligned.
   - Roll: `roll_deg` existed in config but was ignored. It is now implemented.
   - Measured from scene verticals (`fairway/scene_orient.py`, 4 frames): roll −0.05 ± 0.3°. Roll ±0.3° moves the landing ±3.5 px, so roll is not the cause.
   - The same keystone fit gives pitch −0.9 ± 0.6°, versus the 3.7° pitch from the terrain anchors. Tree trunks are weak evidence and iPhone stabilisation can warp the image. I report this but do not apply it.
3. **Scale at the bunker:** 0.160 yd/px across the line, so 33 px ≈ 5.3 yd.
4. **v1 x-residuals trended −0.079 px/frame:** the tracked ball was fading more than the model.
5. **Root cause: fade under-fit.** Lift was fixed at cl 0.19, so any sideways lift came straight out of vertical lift. The "weak" tilt prior (0.2 px/deg, 6.6 px at 33°) outweighed a whole tracked point. Together these biased tilt low.
   - Fix: fit cl (bounded 0.10–0.35, since spin rate is unknown) and cut the prior to 0.05 px/deg.

Result: landing (498.0, 374.6), 8.5 px / 1.4 yd left, inside the bbox.
- Tilt 35.6°, cl 0.213.
- Track rms 1.65 → 1.44 px (x 1.38 → 1.00); x trend +0.058 px/frame.

**Uncertainty:** with tilt fixed at 28° or 44°, rms is only about 0.35–0.45 px worse, and the landing spans x 467–527. The track pins the lateral landing to roughly ±5 yd, not better.

## Ground-following overlay (`fairway/ground_overlay.py`)
The previous outputs are in `output/run_148yd_lateral_fix/`.

**Audit:**
- The flight line was already the projection of the 3D path, which ends at the terrain intersection. Nothing drew at z=0.
- What read as "floating" was that nothing tied the overlay to the ground:
  - the landing marker was a fixed 8 px screen circle/cross;
  - there was no shadow, no ticks, and the line width was constant.

**Now:**
- **Ground shadow:** a trace at z=terrain(r) directly under the ball. Its width is ~0.35 m in world units, so it narrows with depth. It grows with the ball in `traced.mp4`.
- **Landing ring:** 1 m radius, lying in the local tangent plane. The normal comes from dz/dr; the local slope is 11°.
- **Yardage ticks:** 50/100/128/148 yd on the terrain along the tee→bunker line. Ticks that would sit within 9 px of one already drawn are skipped.
- **`landing_closeup.png`:** a 4× crop around the bunker.
- **`summary.json`:** a new `overlay` section holding the verification numbers below.

**Verification (`summary.json` → `overlay`):**
- The ring centre equals the landing projection to 0.0 px.
- Ticks: 128 yd → row 414.0 (water anchor 414); 148 yd → row 374.6 (bunker 375).
- Shadow vs flat z=0 projection: 97–105 px lower on screen in mid-flight, 76 px near landing.
- **Caveat:** the 50 yd (row 424) and 100 yd (row 416) ticks sit on the straight tee→water segment of the profile, which no anchor constrains. They are not verified.

## Bunker interaction layer (`fairway/hazards.py`, tests in `tests/test_hazards.py`)
The previous outputs are in `output/run_148yd_ground_overlay/`.

**Hazard definition:**
- A `Hazard` has a name, a kind (bunker/water/...), an image-space polygon, and a terrain-mapped ground footprint (vertices pushed through `terrain.ground_point`).
- The front bunker is segmented from a median of pre-swing frames:
  - sunlit sand: low saturation and bright;
  - shaded sand under the lip: bluish and low saturation.
- Result: 12-vertex polygon, bbox x 482–525, y 370–380, 299 px², about 23 m² on the ground, spanning 145–151 yd.
- **Test:** ray-casting point-in-polygon on the ball-terrain intersection; points on an edge count as inside. It extends to water or other bunkers by appending a `Hazard`.

**Lie:** "buried lie" when the descent angle to the local ground plane is ≥ 40°, otherwise "clean lie". This run: 53.4°.

**Splash:** 140 sand particles, seed 11, lasting 0.7 s from the landing frame.
- Launched in the local tangent frame (outward, plus along the surface normal, biased along the direction of travel).
- Integrated with gravity in world metres, then projected; size scales with depth and alpha fades.
- The lie marker (crater ring on the slope, half-sunk ball, "IN BUNKER - buried lie" label) persists after landing.
- Shadow, landing ring and ticks are unchanged.

**Results:**
- Real run: hit, 3.8 px inside the polygon, footprint test also true, trigger frame 372.
- No trigger (no splash or lie drawn, no closeups written) for:
  - the flat-terrain run, landing (464.9, 340.2), 38 px outside;
  - the straight fit (352, 377);
  - the legacy 2D model (378, 360);
  - the Shot Tracer endpoint (495, 343).
- Unit tests: `python -m unittest tests.test_hazards`, 7 tests, OK.

## Hole overview map (`--hole-map on|off`, default on)
TV-style illustrative map of the hole in a 400x720 panel to the right of the untouched 1280x720 tracer
view (output 1680x720, H.264 High yuv420p, AAC, +faststart). A side panel was chosen over an inset so the
main view is never covered and every pixel coordinate (landing 498.0, 374.6) is unchanged.

* Data: `data/holes/horseshoe_bend_11.json`, built by `tools/svg_to_hole.py` from the public ariad.golf
  yardage-book SVG (`data/holes/hole-11.svg`, fetched 2026-11-04). Geometry only, redrawn in our palette;
  scale from the SVG's 50-yd bar (7.426 units/yd), origin = tee marker, +y toward the green centre.
* Approximations: rough is the background (not in the source); unfilled contour/tree lines are drawn as
  faint texture only; shading/mowing stripes are decorative; tee box size is nominal (8x6 yd).
* Renderer: `fairway/hole_map.py` (generic, takes any hole JSON). World->map = one rotation aligning the
  sim-world bearing of the measured bunker centre with the map's tee->front-bunker bearing, scale fixed.
* Path: drawn with the same `prim_world(frame)` clock as the 3D overlay - track yellow to frame 240,
  white dashed predicted to landing (frame 371.2), then landing marker + "IN BUNKER - buried lie".
* Verification in `summary.json -> hole_map` (endpoint inside the map's front bunker polygon).
* Future source: Golf Intelligence by Stracka API (needs credentials; not connected).

## Score bug (`--scoreboard on|off`, default on)
`fairway/scoreboard.py` draws a broadcast-style score bug top-left of the camera view, replacing the old
header line "Hole 11 · Par 3 · 148 yds carry (Blue) · 165 card" (all four items kept: hole box, PAR, "165 YD BLUE",
"148 YD CARRY"). Driven by `RoundState` (hole, par, tee/card, player, running score vs par, thru, strokes before).
Flags: `--sb-hole 11 --sb-par 3 --sb-player PLAYER --sb-to-par 0 --sb-thru 10 --sb-strokes-before 0`.
**PLACEHOLDER defaults:** player "PLAYER", running score "E" thru 10 - not a real round. Shot dot 1 fills (track
yellow) at impact, frame 218 / 7.27 s. The hole is NOT auto-scored: the ball ends in the front bunker, hole unfinished.

## Pin marker (`--pin-marker on|off`, default on)
`fairway/pin_marker.py`: static marker in the camera view - track-yellow round flag badge on a tapered stem,
short dashed drop line, perspective ring (r 4 m, `ground_overlay.draw_landing_ring`) in the sloped green's
tangent plane, label "168y". Placement: the flagstick is NOT resolvable in the pre-swing frames (green in
shadow behind tree trunks), so the pin = map green centre (167.7 yd from tee) rotated into the sim world with
the map's bunker alignment, put on the slope terrain (z -6.15 m), projected -> base px (529.2, 344.5).
Confidence medium (actual pin position on the day unknown). Map panel pin icon unchanged.

## Carry gating, smaller pin, yardage markers (2026-11-04)
* Every carry readout is hidden until the landing frame (371.2): scoreboard row 3 reads "165 YD BLUE" before,
  "165 YD BLUE - 148 YD CARRY" from frame 372; map "CARRY 148 YD" already appears only at landing; the legacy
  header (`--scoreboard off`) is gated the same way.
* Pin marker scaled to ~60 % (badge r 8, stem 35 px, label 0.48), ring 3 m.
* `fairway/yardage_markers.py` (`--yardage-markers on|off`, default on): small ground tick + leader + black
  pill "128y WATER" (far edge of front water on tee->pin line), "144y BUNKER" (front-bunker point nearest tee),
  "151y FRONT" (green point nearest tee). Points from the hole JSON polygons -> world (map alignment) -> slope
  terrain -> camera. Labels laid out greedily to avoid each other, the pin marker and the IN BUNKER label.
  Static, kept after landing (the IN BUNKER label is drawn on top).
* Text outlines in the scoreboard and pin label now use a dilated mask (old thick-outline pass drifted right and ghosted the last letter).
* 144y and 128y are image-anchored (pre-swing median frame): bunker front lip (509,380) and water back/far edge (529,393); model-projected points and px differences are in summary.json. 128y = far edge of front water on tee->pin line, 127.8 yd (near edge 98.1 yd).

## Yardage markers without front-of-green (2026-11-06)
151y FRONT (green polygon nearest tee) is no longer drawn. Only 128y (water carry, back/far edge of the
visible water strip) and 144y (front lip of the front bunker) remain, image-anchored, no ticks/leaders,
subtle off-white soft-halo style. Positions unchanged from render_yardages_nolines_20261104.

## Lie read in the score bug (2026-11-06)
After landing, the former floating "IN BUNKER - buried lie" label (hazards.draw_lie) is drawn as an extra
strip under the top-left score bug (fairway/scoreboard.py), driven by hazards.evaluate's lie + hazard name
via scoreboard.lie_label(). The in-scene crater + sand splash stay; only the floating text is removed
(draw_lie(..., label=False)). Before landing the bug is unchanged.

## Hazard flyouts + map inset (2026-11-06)
* 128y / 144y are flyouts: thin soft-white leader from the image-anchored hazard point up-right to a
  soft off-white label (bunker upper, water lower so leaders do not cross). Visible from frame 0 until
  impact (frame 218 / 7.27 s), fading out over ~0.25 s; never shown after impact.
* Hole map is no longer a 400 px side panel. It is a 220x400 inset composited into the 1280x720 camera
  view at bottom-right (org 1044,304), translucent dark backing, rounded edge. Output is 1280x720.

## Bold hazard flyouts + neon pin (2026-11-06)
Flyout leaders: water (128y) bright blue #2F9BFF, bunker (144y) bright orange #FF8A1F, both with dark
outline (~3 px core). White bold numbers with strong dark halo; colored chip + filled/ringed anchor
marker on the hazard edge. Pin marker recolored to neon lime #39FF14 (badge, stem, ring, accent).

## Thin tinted flyouts + 7 IRON in score bug (2026-11-06)
Flyout leaders ~1 px core + 1 px dark outline; numbers tinted to match
(water line #2F9BFF / number #7CC0FF; bunker line #FF8A1F / number #FFB060). Color chip removed.
Score bug row 3: "165 YD BLUE - 7 IRON" (and " - 148 YD CARRY" after landing). Flag `--sb-club`.
Reference shot was a 7 iron (also in summary.json -> reference_shot).

## Pin hide after landing + realistic sand splash (2026-11-06)
* Pin marker (neon #39FF14) hard-cuts off at the detected impact frame (`impact` from `find_tee_and_impact`); fully visible on frames 0..impact-1, gone from impact onward. Map inset flag stays.
* Pin-at-impact change (2026-11-06, t62u): was landing-frame fade; now driven by `impact` variable. Render: `output/render_pin_impact_20261106/`.
* Sand splash is **realistic only** (cartoon skin removed): denser forward fan of fine sand-colored
  grains with natural color variation and motion streaks (no dust haze, no outlines),
  ~2.0× the original subtle spray height/width, duration ~1.15 s, larger displaced-sand crater (~1.0 m).
  Flyout hazard anchor dots halved (~3 px outer ring; lines/numbers unchanged).
* `--splash-style` / `--concept-still` removed.

## Bigger realistic splash (2026-11-06, t61u)
Cartoon splash deleted. Restored and scaled the original realistic spray. Render:
`output/render_real_splash_big_20261106/`.

## PGA TO HOLE pin + drive row (2026-11-06, t64u)
* Pin default style `--pin-style tohole`: compact two-row navy/white "TO HOLE" / "NNN YDS" flag with a
  thin white pole to the pin point (no ring, no neon badge). `--pin-style neon` restores the prior look.
  Hard-cut hide at impact unchanged.
* Score bug: on par 4/5 only, after the tee shot rests (or when `--sb-strokes-before >= 1`), a white
  strip shows `DRIVE: NNN YDS    TO HOLE: NNN YDS`. Never on par 3. Manual overrides:
  `--sb-drive-yds`, `--sb-to-hole-yds`. Tracker fallback uses carry/landing (roll not modelled).
* Self-check (no video): `output/selfcheck_tohole_drive_20261106/`.

## Post-shot flyover (2026-11-06, t67u)
After the main clip (post sand-splash), hard-cut into a stylized 3D flyover of hole 11 built from
the ariad.golf hole-map geometry draped on the slope terrain (NOT real imagery). Camera tracks
high from behind the tee along the right side, decelerates to a hover over the landing, holds
~1.75 s. Ball path is the fitted 3D trajectory, fully drawn from frame 0. Top-right badge
`HOLE 11 | PAR 3 | YARDS 165`; landing label pops mid-move. Score bug stays; map inset dropped
during flyover. Flags: `--flyover on|off` (default **off** as of t68u; use `run_flyover.py` for standalone whole-hole flyover), `--flyover-secs`, `--flyover-hold-secs`.
Render: `output/render_flyover_20261106/`.

## Whole-hole standalone flyover (2026-11-06, t68u)
In-clip post-shot flyover disabled by default. Shot-flyover path kept as
`python run_flyover.py --mode whole_hole` (ball trace + landing label). Superseded for
default use by the pre-shot hole preview (t69u).

## Pre-shot hole preview (2026-11-06, t69u)
Broadcast-style hole preview (no ball, no landing, no score bug, no player legend).
`python run_flyover.py --mode preview` (default) → `output/hole_preview_hole11_20261106/`.
Camera: high behind Blue tee → glide full length → hover high so water, bunkers, and green
stay in frame (~9.5 s move + 2.5 s hold). Hole badge top-right; small yardage callouts
(128 / 144 / 151 / 168 YDS). Painter's-order + hazard second pass so bunkers are not covered
by rough. Modes: `preview` | `whole_hole` | `post_shot`.


## Face recognition / round session (optional)

Optional layer (`--faces on`); default `off` so existing shot renders are unchanged.

**Setup a round (voice + face, no menus):**

```bash
.venv/bin/python tools/setup_round.py new --out output/sessions
.venv/bin/python tools/setup_round.py enroll --session output/sessions/<id> \
    --video path/to/face.mp4 --wav path/to/name.wav
```

Each golfer walks up, says e.g. "I'm player one, my name is Jordan"; the app
captures the face from the video frames around that utterance.

**Play / render with face layer:**

```bash
.venv/bin/python run.py --faces on --session output/sessions/<id> --out output/run_faces
```

Models: YuNet + SFace ONNX under `data/models/` (OpenCV zoo). STT: vosk small
en-us under `data/vosk/`. Cosine match threshold is the documented SFace LFW
value 0.363 (not tuned on Fairway Trace data). Missing models fail soft.

Shot crediting: whoever most recently showed their face before impact is
credited; same golfer may hit twice; recording restart clears current golfer.
Unknown faces show no graphic and recording continues.
