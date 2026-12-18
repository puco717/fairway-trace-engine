# Fairway Trace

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
