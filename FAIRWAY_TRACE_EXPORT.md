# Fairway Trace — engine export

Compiled on Sunday, November 29, 2026 (America/New_York) from the Python prototype at `/workspace/fairway-trace/tracer`. This package is meant to get the engine source and the app's feature / to-do list out of the main Grok Bot chat.

Companion files:

- `/workspace/fairway-export/fairway-trace-engine.zip` — source, README, requirements, tests, tools, and `data/holes` (no Vosk model, no ONNX models, no `output/`, no sample media, no `__pycache__`, no backups)
- `/workspace/fairway-export/TODO.md` — the to-do / feature list only

The iOS app built in Grok Build is **not** in this tree. This export is the Python tracer prototype only.

---

## Engine architecture

Fairway Trace is a Python 3 shot-tracer prototype for a single calibrated hole: hole 11 (par 3) at Horseshoe Bend Country Club in Roswell, GA. The core package is `fairway/*.py`. It depends only on numpy and OpenCV in the tracking / physics / overlay path so those modules can be ported to iOS. Optional face and voice setup also use OpenCV's YuNet + SFace ONNX models and the Vosk small English model (downloaded under `data/models/` and `data/vosk/`, not included in the zip).

The entry point is `run.py`. It loads a tee-shot clip, finds the teed ball and the impact frame, tracks the ball with a classical motion-gated detector (frame differencing, not a neural net in this prototype), and fits a 3D ballistic trajectory (gravity, quadratic drag, backspin lift, optional spin-axis tilt) with a Levenberg-Marquardt fit in numpy. A pinhole camera is built from the iPhone 15 Plus horizontal field of view, camera height, and horizon row. Ground is a tee-to-green slope model (`fairway/terrain.py`) fitted so mapped yardages land on their observed image rows (about a 20 ft drop tee to green). Default carry is 148 yards: the measured Blue-tee distance to the center of the front bunker, which is the ground-truth landing.

Overlays are drawn back onto the camera frames: a solid tracer on tracked frames and a dashed estimate after the ball is lost; a ground-following shadow and landing ring; hazard interaction (bunker splash and lie read); yardage flyouts that hide after impact; a PGA-style "TO HOLE" pin that hides at impact; a broadcast score bug; and a TV-style hole-overview inset drawn from stylized hole JSON (not satellite imagery). `run_flyover.py` renders a separate stylized 3D hole preview / flyover from the same hole geometry draped on the slope.

An optional `--faces on` layer adds a round session: one-button voice + face enrollment, recognition during a recording, a player graphic, and shot credit to the golfer who last showed their face before impact. That layer is off by default so existing shot renders stay unchanged.

Reference hole geometry lives in `data/holes/`: a public ariad.golf yardage-book SVG and the JSON produced from it by `tools/svg_to_hole.py`. Tests under `tests/` cover hazards, flyover modes, the score-bug drive row, and the face / session / credit / voice path.

---

## Engine file table

Paths are relative to the `tracer/` project root. Line counts are `wc -l` (newline count). `data/holes/hole-11.svg` is a single-line SVG with no newline, so `wc -l` reports 0; the file is 23,333 bytes.

| Path | Lines | Summary |
|---|---:|---|
| `README.md` | 313 | Prototype handbook: how to run `run.py` / `run_flyover.py`, module map, comparison notes vs the Shot Tracer app, and a dated changelog of calibration and overlay work (slope model, lateral-aim fix, bunker layer, score bug, pin, flyouts, flyover/preview, face/round session). No roadmap or "next steps" section. |
| `requirements.txt` | 4 | Pinned dependencies: `numpy`, `opencv-python-headless`, `vosk`, `soundfile`. Core tracing needs only the first two. |
| `run.py` | 926 | Main pipeline. `main()` loads video, detects tee and impact, tracks the ball, fits auto (and optional legacy) 3D/2D paths, writes CSV/JSON/preview/comparison videos, and composites every overlay from flags (`--scoreboard`, `--pin-marker`, `--yardage-markers`, `--hole-map`, `--flyover`, `--faces`, `--terrain`, `--carry-yds`, and score-bug placeholders). Key helpers: `load_video`, `make_cam`, `aim_at_target`, `lateral_report`, `errors`. |
| `run_flyover.py` | 219 | Standalone stylized flyover / hole-preview renderer for hole 11. `--mode preview` (default) is a pre-shot broadcast fly-through with no ball; `whole_hole` and `post_shot` keep ball trace / landing variants. `main()` and `_encode()` write the output clip and a summary. |
| `diag_lateral.py` | 32 | Short diagnostic used when the 148-yard slope fit was landing left of the front bunker. Prints camera geometry and a `report()` of landing vs bunker center (`B`) and a second point (`P2`). Not part of the normal render path. |
| `fairway/__init__.py` | 1 | Package docstring only: "Fairway Trace golf shot-tracer prototype (numpy + OpenCV only in core)." |
| `fairway/config.py` | 77 | Central configuration. Paths, tee table, hole label, and dataclasses `CameraConfig`, `BallConfig`, `DetectorConfig`, `TrackerConfig`, plus `Config` with `carry_m()`. Distances in metres, angles in degrees. Documents the iPhone 15 Plus HFOV and that stabilization crop is not modelled. |
| `fairway/detector.py` | 68 | Classical small-blob ball detector. `BallDetector.candidates()` uses min of two frame diffs, a pre-swing median background, a large-blob mask for golfer/club, and area/aspect gates. `Candidate` holds each hit. No neural net. |
| `fairway/tracker.py` | 121 | Tee-ball and impact detection plus the motion-gated tracker. `find_tee_and_impact()` finds the bright blob that vanishes for good. `BallTracker.track()` walks frames with decaying-velocity prediction and size/contrast rejection. States: DETECTED, PREDICTED, LANDED (and exited). `TrackPoint` is one sample. |
| `fairway/camera.py` | 69 | Pinhole camera on a ground plane. `PinholeCamera` sets focal length from HFOV, pitch from the horizon row, and position from the tee pixel plus camera height. `ray()`, `project()`, and `describe()` convert between image pixels and world metres (origin at the tee, Z up). Lateral offset only defines the named target-line heading. |
| `fairway/trajectory3d.py` | 193 | Ball flight physics and fitting. `simulate()` is an RK4 ballistic model (gravity, quadratic drag, backspin lift, spin-axis tilt) that stops at the terrain surface. `Fit3D` uses bounded numpy Levenberg-Marquardt (`lm`) to fit v0, elevation, heading, impact sub-frame, and optional tilt, with a carry constraint. `Legacy2D` is the old mirrored image-space parabola, kept for comparison. |
| `fairway/terrain.py` | 106 | Tee-to-green height model `z(r)`. `Terrain` is piecewise-linear in horizontal distance from the tee; `slope_terrain()` / `fit_slope()` fit horizon row and water/green heights so camera-projected anchors (128/144/148/153 yd, plus a 20 ft green-centre prior) hit their observed rows. `ground_point()` and `pixel_yards()` intersect a pixel ray with the surface. |
| `fairway/shottracer.py` | 85 | Analysis-only helper to pull the commercial Shot Tracer app's red line out of a reference render (`red_mask`, `frame_offset`, `extract`) so this prototype can be compared frame-by-frame. Not used to draw Fairway Trace's own tracer. |
| `fairway/renderer.py` | 69 | Low-level drawing: `polyline` for tracked flight, `dashed` for estimated segments, `legend`, and `put_label()` (a drawn middle dot, because OpenCV fonts lack that character). |
| `fairway/ground_overlay.py` | 104 | Overlays that sit on the sloped terrain rather than a flat plane: `draw_shadow` (ground trace under the ball), `draw_landing_ring` in the local tangent plane, and yardage ticks along the tee-to-target line (`draw_ticks`, `tick_points`). |
| `fairway/hazards.py` | 282 | Image-space hazard polygons with a terrain footprint, point-in-hazard tests, and the bunker interaction layer. `Hazard`, `evaluate()`, `segment_sand()`, and `descent_angle_deg()` decide the lie; `Splash` draws a deterministic realistic sand spray; `draw_lie()` sinks the ball in a small crater. |
| `fairway/hole_map.py` | 232 | TV-style hole overview (illustrative, not imagery) from `data/holes/*.json`. `HoleMap` maps hole-frame yards to the panel, `align()` rotates the sim world so the measured front-bunker bearing matches the map, and `draw_flight()` / `draw_landing()` / `composite_inset()` paint the synced ground track as a right-side broadcast inset. |
| `fairway/pin_marker.py` | 133 | Static pin graphic in the camera view. Default style `tohole` is a compact navy/white "TO HOLE / NNN YDS" flag with a thin pole; `neon` is the earlier badge and ground ring. The pin is the map's green centre, rotated with the same alignment as the hole map, placed on the slope, and projected through the camera. Hidden at impact by the runner. |
| `fairway/yardage_markers.py` | 274 | Pre-shot hazard flyouts (water carry, bunker front, optional green front) from hole-JSON polygons. `feature_points()`, `build()`, `image_anchor()`, and `layout()` place thin leaders and large outlined yardage pills; `draw()` renders them. They are shown until the ball is hit, then removed. |
| `fairway/scoreboard.py` | 171 | Broadcast score bug in the top-left. `RoundState` holds placeholder round data (hole, par, to-par, thru, club, optional drive / to-hole). `draw()` updates strokes at impact, can show a lie read ("IN BUNKER - buried lie"), and on par 4/5 after the tee shot rests can show a DRIVE / TO HOLE row. The hole is not auto-finished. Roll is not modelled. |
| `fairway/scene_orient.py` | 42 | Estimates camera pitch and roll from scene verticals (tree trunks, walls) using Sobel edges and a pinhole lean model. `measure_leans()` and `fit_pitch_roll()` return degrees and residual RMS. Used as a scene-geometry check, not the main camera constructor. |
| `fairway/flyover.py` | 670 | Stylized 3D hole preview / flyover (not real imagery): ariad.golf geometry draped on the slope, perspective camera, painter's-algorithm fill. Modes: `preview`, `whole_hole`, `post_shot`. `FlyoverScene`, `camera_path()`, `render_frame()`, `render()`, `preview_callouts()`, and a bunker visibility check. In-clip post-shot flyover exists but is off by default in `run.py`. |
| `fairway/round_session.py` | 219 | Round container for golfers, recordings, clips, and face embeddings. `RoundSession` (plus `Golfer`, `Recording`, `ClipRef`) can start/stop recordings, persist to disk (`save` / `load`), and credit shots. Current-golfer state is cleared on `begin_recording()`. `new_session()` creates a folder. |
| `fairway/golfer_setup.py` | 79 | One-button enrollment: `enroll_golfer()` parses a name from audio, captures averaged face embeddings from nearby video frames (`capture_embeddings_from_frames`, `load_video_frames`), and stores them on the session. No menus. |
| `fairway/voice_label.py` | 182 | Offline Vosk speech-to-text and utterance parsing for setup phrases such as "I'm player one, my name is Jordan." `transcribe_wav()`, `parse_golfer_utterance()`, and `label_from_audio()` return a `ParsedLabel` (player number, name, optional handicap), with fallbacks if speech is incomplete. |
| `fairway/face_id.py` | 193 | YuNet detection + SFace recognition. `FaceID` is fail-soft if ONNX models are missing. Cosine threshold is the documented SFace LFW value 0.363. `FaceTracker` runs detection every N frames at reduced resolution and remembers the last match. `FaceHit` is one detection. |
| `fairway/faces_play.py` | 75 | Glue for the optional face layer during a recording (`--faces on`). `FacesRuntime` and `try_load()` recognize, draw the player chip, and credit the shot, all fail-soft so a missing session or model cannot crash tracking. |
| `fairway/player_graphic.py` | 74 | Broadcast-style name + handicap chip, visually matched to the score bug. `draw()` paints it top-left when a face is known; unknown / empty names draw nothing. `draw_face_box()` is debug-only. |
| `fairway/shot_credit.py` | 58 | Shot credit rule: the golfer whose face was most recently seen *before* impact is credited; the same golfer may be credited twice; unknown is `unassigned`; a recording restart clears state. `ShotCreditor` and `FaceSighting` implement that. |
| `tools/download_face_models.py` | 19 | Downloads YuNet and SFace ONNX models from the OpenCV zoo into `data/models/`. |
| `tools/setup_round.py` | 70 | CLI to create or extend a round session: `new`, `enroll`, and `show`. Wraps `fairway.golfer_setup` / `round_session`. |
| `tools/svg_to_hole.py` | 66 | Converts a public ariad.golf yardage-book SVG into generic hole JSON (geometry only; the map is redrawn by `hole_map.py`). Hole frame: origin at the tee, +y downrange, +x right, units in yards. Classification is by SVG fill colours. `subpaths()`, `main()`. |
| `data/holes/horseshoe_bend_11.json` | 5300 | Hole 11 geometry for Horseshoe Bend Country Club: tees, green centre, 48 features (fairway, bunkers, water, green, etc.), yardage dots, and metadata (par 3, ~168 yd tee to green, −20 ft elevation). Produced from the SVG. |
| `data/holes/hole-11.svg` | 0 | Source ariad.golf yardage-book SVG (single 23,333-byte line, no newline). Input to `tools/svg_to_hole.py`. |
| `tests/test_face_id.py` | 66 | Face-ID tests: soft-fail without models, documented cosine threshold, real-image detect/match when models exist, and tracker reset. Classes: `TestFaceIDSoftFail`, `TestFaceIDReal`, `TestFaceTrackerReset`. |
| `tests/test_faces_smoke.py` | 86 | Synthetic end-to-end smoke (`TestSyntheticSmoke`): enroll, recognize, credit, and restart using sample face images and TTS audio, not real golfers. |
| `tests/test_flyover.py` | 143 | Flyover timing, camera-path end poses for preview / whole-hole / post-shot, and checks that preview draws no ball trace or landing label (`TestFlyoverTiming`, `TestPreviewNoTrace`). |
| `tests/test_hazards.py` | 62 | Point-in-polygon, bunker trigger / lie, and sand segmentation tests (`TestPIP`, `TestBunker`, `TestSegment`). |
| `tests/test_player_graphic.py` | 26 | Player-chip formatting and drawing, including the empty-name no-draw case (`TestPlayerGraphic`). |
| `tests/test_round_session.py` | 49 | Session save/load round-trip and the rule that `begin_recording()` clears the current golfer (`TestSessionPersistence`, `TestRecordingRestart`). |
| `tests/test_scoreboard_drive.py` | 53 | When the DRIVE / TO HOLE row appears: never on par 3, only after the tee shot has landed on par 4, always on later par-5 shots, hidden if values are missing (`TestDriveRow`). |
| `tests/test_shot_credit.py` | 42 | Credit rules: most recent pre-impact face, same golfer twice, unknown → unassigned, post-impact face ignored, restart clears (`TestShotCredit`). |
| `tests/test_voice_label.py` | 60 | Utterance parsing (full phrase, name only, handicap, digits) and missing-wav fallback (`TestParse`, `TestAudioFallback`). |

**43 files** in this table. The zip uses the same set, rooted at `tracer/`.

Not in the zip (present on the box, but not engine source): `data/models/*.onnx`, `data/vosk/`, `data/samples/` media, `output/` renders and logs, `__pycache__`, and backup trees under `/workspace/fairway-trace/backup`, `/workspace/fairway-trace/tracer/backup`, and `/workspace/fairway-backups`. Sibling folders `flyover-reference`, `test-reference`, and `ui-examples` are reference media, not the engine package.

---

## To-do list / roadmap

### Status of the official list

There is **no standalone TODO, roadmap, or "next steps" file** in the prototype, in `/workspace` or `/home/box` notes, in Pages/canvases, or in shared memory. A repo with git history was not present. Engine source has **no `TODO` / `FIXME` / `XXX` comments**.

The list the main app kept is the **saved Fairway Trace feature list / to-do list** in the main teammate bot **Grok Bot** (agent id `0b11060b-be17-458a-9806-a5ea0941b90f`). Confirmed "Yes, save it" when asked "Want me to save your full feature list so I can keep it updated as the app changes?" The bot replied that it had "saved all 16 features" and would add new items as they came up. It later referred to "the saved feature list I keep for you" and to "the Fairway Trace to-do list."

That living list was **not stored as a file I can read**. It is not in the bot's on-disk `store.db`, not in a Word document still on the box, and not in shared memory. The two Word docs (`Fairway_Trace_Feature_List_Part1.docx`, `Fairway_Trace_Feature_List_Part2.docx`) were created in that chat, then **lost in a cloud-computer restart**, and a rebuild was offered but not found later in the transcript.

What follows is therefore a **verbatim reconstruction from that Grok Bot transcript**, with each source noted. Nothing below is invented. A shorter copy of this section is in `TODO.md`.

### A. First saved list (the "16 features")

Source: Grok Bot transcript, user messages that stated the call list, and the assistant reply "I've saved all 16 features." The bot never posted a numbered 16-item breakdown in the chat. The fullest call list, quoted in full, is:

> shot tracer that traces the ball and estimates trajectory when the ball is lost so it never loses it; distance shown on the tracer; Google-Maps-style hole overview showing where the ball lands; hole info like bunkers and distances; yardage lines at 200/250/300 from the tee; eventual live streaming; recordable sessions (per-shot or full round) with cloud storage considerations; optional cheap Wi-Fi/Bluetooth camera as an alternative to the phone camera for battery/heat; opening-round player detection with names over heads like TV golf coverage; AI announcer studio that turns a recorded round into a TV-style match with banners, shareable to friends/social media; per-shot clips stitched into one broadcast-style video in the cloud; auto-trim setting using five seconds before and after each shot; testing on iPhone; App Store path for iPhone and Android.

### B. Word feature list, part 1 — Core Shot Tracking, Hole Overview, Players and Scoring

Source: Grok Bot transcript, user request to create `Fairway_Trace_Feature_List_Part1.docx`, "Use his exact words and intent." The .docx itself is not on the box; this is the dictation used to build it.

**CORE SHOT TRACKING**

- shot tracer tracing the ball
- estimates trajectory when ball is lost so it never loses it
- distance shown on tracer
- tracer customizable (color, thickness, full line vs short line following ball)
- paid cosmetic tracer graphics (train, gopher) cosmetic only
- paid cosmetic ball skins (beach ball, basketball) swapping to tracer after hit
- paid cosmetic club skins (fish, fishing pole) cosmetic only
- optional putt tracer on/off
- cup celebration cosmetics (explosion, fireworks)
- virtual target game mode (circle on fairway, landing triggers celebration)
- voice-called club as on-screen infographic
- infographic shows distance to hole (yards on fairway, feet on green like broadcasts)
- voice-commanded mulligan removes previous shot
- club head speed and ball speed REMOVED (not feasible at 720p)
- 720p is baseline, everything must work there

**HOLE OVERVIEW**

- Google-Maps-style hole overview showing where ball lands
- hole info (bunkers, distances)
- yardage lines (200/250/300 from tee)
- GPS tracking of phone
- green contour overlay from fixed camera at green edge
- putt line visualization (golfer's actual lined-up line vs estimated break line — live preferred, post-round editing acceptable)
- wind direction and speed overlay

**PLAYERS/SCORING**

- opening-round player detection with names over heads like TV coverage
- zero-manual-entry score tracking (knows who's who, counts shots, knows par)
- handicap calculator from tracked rounds
- group leaderboard
- closest to the pin contest mode

### C. Word feature list, part 2 — Recording/Streaming/Editing, USGA Rules, Setup/UX, Delivery, Removed or Deferred

Source: Grok Bot transcript, user request to create `Fairway_Trace_Feature_List_Part2.docx`, "Use his exact words and intent." The .docx itself is not on the box; this is the dictation used to build it.

**RECORDING/STREAMING/EDITING**

- live streaming
- recordable per-shot or full round
- cloud storage
- optional cheap Wi-Fi/Bluetooth camera alternative to phone camera
- AI announcer studio (TV-style match, Golf Channel-style announcers, banners, shareable)
- per-shot clips stitched into broadcast-style video
- auto-trim setting (5 seconds before/after each shot)
- paid final-video edit options (fans, billboards)
- personal profiles with custom celebration triggers (e.g., driver over 270 = crowd goes crazy)
- best shot of the day REMOVED
- shot of the week REMOVED
- practice range mode measuring carry distance
- shareable round card (scorecard, best shots, highlights)

**USGA RULES**

- access USGA rules mid-round (e.g., ball in water, what to do now)

**SETUP/UX**

- Steve Jobs approach, intuitive, no manual needed
- phone on stand behind golfer, not held
- camera guidance 15 feet behind chest height but must handle 6 feet
- app auto-determines camera-to-ball distance (ball size in frame, GPS) — never ask user
- only interact when necessary (club, mulligan)

**DELIVERY**

- iPhone prototyping first
- steps to test on phone
- App Store iPhone first then Android
- paid add-ons (tracer graphics, ball skins, club skins, video edits)

**Removed or Deferred**

- club head speed
- ball speed
- shot of the week
- best shot of the day

### D. Items later added to the saved list / to-do list

These were explicitly added after the Word docs, in the same Grok Bot transcript.

1. **UI skins** — a new paid option, a selectable theme that changes how the app looks, listed next to tracer graphics, ball skins, club skins, and video edits. Source: user asked to add UI skins to the paid-options list; assistant: "I've added UI skins to the Fairway Trace paid options" and said they now appear on "the saved feature list." The bot also noted the iOS app code was not on its computer, so only the saved list (and a possible Word rebuild) was updated.

2. **End-of-clip piece, like a replay** — "Put on the list to add something at the end of a clip like a replay or something else." Assistant: "I added an end-of-clip piece, like a replay, to the Fairway Trace to-do list. A slow-motion replay of the ball flight or a short shot summary card would both work well there whenever you want to try one."

3. **Fairways hit and greens in regulation** — user: "Add to list. Fairways hit and greens in regulation." Assistant: "Added fairways hit and greens in regulation to the Fairway Trace list."

### E. Related agreed design (not the to-do list)

The following was posted to the same Grok Bot chat as the agreed round-session design (user asked for this exact structure and wording; assistant posted it as follows). It is a flow, not a backlog. The implementation is in `fairway/round_session.py`, `golfer_setup.py`, `shot_credit.py`, and `tools/setup_round.py`.

**Fairway Trace — Round Session Flow**

1. **Begin a round** — starts a new session that holds everything for that round.
2. **Set up golfers** — one button. Each golfer walks up to the camera, says their name (e.g., "I'm player one, my name is Jordan"), and the app captures their face at that moment and ties it to the name. No menus, no tapping — just talk.
3. **Record as needed** — start and stop recording freely (car rides, bathroom breaks, etc.). All recordings stay inside the same round session.
4. **Faces persist for the whole round** — once labeled, a golfer's face and name carry across every recording; nobody re-labels between holes.
5. **Auto-detect on restart** — when recording stops and starts again, the app does not remember whose turn it was; it re-detects the next golfer when the camera comes back on.
6. **During play** — a glance at the camera identifies the golfer, pulls up their graphic info (name, handicap, etc.), and the tracer follows their ball. Unknown faces show no graphic and recording continues.

This is the agreed design for the Python prototype I'll build next (face recognition plus round-session logic). After that, it gets translated into the Swift module for the iOS app.

---

## Derived notes (not an official list)

These are **not** from a written roadmap. They are labeled so they are not mixed with the verbatim list above.

- No `TODO` / `FIXME` comments in the engine source.
- README is a changelog of completed prototype work, not a backlog.
- Code/README limitations called out in place: roll is not modelled (the drive number falls back to carry); iPhone video-stabilization crop is not modelled; "plus two" / "scratch" handicap phrases are ignored for now in `voice_label.py`; exact pin position on the day is unknown; in-clip post-shot flyover and the face layer default to off.
- The iOS / Grok Build project is separate from this Python prototype.
- The two Word feature-list documents were lost in a restart and were not found rebuilt on this box.
