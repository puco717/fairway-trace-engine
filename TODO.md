# Fairway Trace — to-do list / roadmap

Compiled on Sunday, November 29, 2026 (America/New_York).

## Status

There is **no standalone TODO, roadmap, or "next steps" file** in `/workspace/fairway-trace`, `/workspace/fairway-backups`, `/home/box` notes, Pages/canvases, or shared memory. Engine source has **no `TODO` / `FIXME` / `XXX` comments**. No git repo was present.

The list the main app kept is the **saved Fairway Trace feature list / to-do list** in the main teammate bot **Grok Bot** (agent id `0b11060b-be17-458a-9806-a5ea0941b90f`). Confirmed "Yes, save it" when asked to save the full feature list and keep it updated. The bot said it had "saved all 16 features" and would add new items as they came up. It later called this "the saved feature list" and "the Fairway Trace to-do list."

That living list was **not stored as a file that can still be read**. It is not in the bot's `store.db`, not in shared memory, and the Word docs (`Fairway_Trace_Feature_List_Part1.docx`, `Fairway_Trace_Feature_List_Part2.docx`) were **lost in a cloud-computer restart** and were not found rebuilt.

The text below is a **verbatim reconstruction from that Grok Bot transcript**, with sources noted. Nothing is invented.

---

## A. First saved list (the "16 features")

Source: Grok Bot transcript — the call list the user asked the bot to work from, and the assistant reply "I've saved all 16 features." The bot never posted a numbered 16-item breakdown in the chat. The fullest call list, quoted in full:

> shot tracer that traces the ball and estimates trajectory when the ball is lost so it never loses it; distance shown on the tracer; Google-Maps-style hole overview showing where the ball lands; hole info like bunkers and distances; yardage lines at 200/250/300 from the tee; eventual live streaming; recordable sessions (per-shot or full round) with cloud storage considerations; optional cheap Wi-Fi/Bluetooth camera as an alternative to the phone camera for battery/heat; opening-round player detection with names over heads like TV golf coverage; AI announcer studio that turns a recorded round into a TV-style match with banners, shareable to friends/social media; per-shot clips stitched into one broadcast-style video in the cloud; auto-trim setting using five seconds before and after each shot; testing on iPhone; App Store path for iPhone and Android.

---

## B. Word feature list, part 1 — Core Shot Tracking, Hole Overview, Players and Scoring

Source: Grok Bot transcript, user request to create `Fairway_Trace_Feature_List_Part1.docx`, "Use his exact words and intent." The .docx is not on the box; this is the dictation used to build it.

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

---

## C. Word feature list, part 2 — Recording/Streaming/Editing, USGA Rules, Setup/UX, Delivery, Removed or Deferred

Source: Grok Bot transcript, user request to create `Fairway_Trace_Feature_List_Part2.docx`, "Use his exact words and intent." The .docx is not on the box; this is the dictation used to build it.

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

---

## D. Items later added to the saved list / to-do list

These were explicitly added after the Word docs, in the same Grok Bot transcript.

1. **UI skins** — a new paid option, a selectable theme that changes how the app looks, listed next to tracer graphics, ball skins, club skins, and video edits. Source: user asked to add UI skins to the paid-options list; assistant confirmed they were added to "the saved feature list." (iOS app code was not on the bot's computer, so only the saved list was updated.)

2. **End-of-clip piece, like a replay** — User: "Put on the list to add something at the end of a clip like a replay or something else." Assistant: "I added an end-of-clip piece, like a replay, to the Fairway Trace to-do list. A slow-motion replay of the ball flight or a short shot summary card would both work well there whenever you want to try one."

3. **Fairways hit and greens in regulation** — User: "Add to list. Fairways hit and greens in regulation." Assistant: "Added fairways hit and greens in regulation to the Fairway Trace list."

---

## E. Derived notes (not an official list)

These are **not** from a written roadmap. They are listed separately so they are not mixed with the verbatim list above.

- No `TODO` / `FIXME` comments in the engine source.
- README is a changelog of completed prototype work, not a backlog.
- Code/README limitations called out in place: roll is not modelled (drive number falls back to carry); iPhone video-stabilization crop is not modelled; "plus two" / "scratch" handicap phrases are ignored for now in `voice_label.py`; exact pin position on the day is unknown; in-clip post-shot flyover and the face layer default to off.
- The iOS / Grok Build project is separate from this Python prototype.
- The two Word feature-list documents were lost in a restart and were not found rebuilt on this box.
