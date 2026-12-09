# Data ready for pose (2026-12-09)

Built from `pkl/` on main plus your tap labels. Nothing was committed to the repo; copy these over `pkl/` yourself.

## What changed
- **Tap labels merged** from `labels/G4_taps.csv` and `labels/G6_taps.csv` into `shots.csv`: contact_sec, align_method = frame/tap, verified = 1. The 5 G4 shots skipped while tapping are `align_method = skip`, with no time.
- **G6 re-aligned** using your 183 taps (rallies 1-18) as fixed pins, the hit model, and game end = 3345 s (from the scoreboard). Rallies 19-43 now run 2608-3292 s instead of overshooting past the end of the match. They're auto times, so check the rallies marked CHECK in `G6_rallies_check.csv`.
- **usable** filled for every timed shot in G4-G10: 1 only if the whole window from contact-1.0 s to contact+0.2 s is the wide court view. Untimed shots are 0.
- **camera_views.csv** (new): per game, every wide-view span (start, end, in YouTube seconds). Everything between spans is a cut, replay or close-up.
- **games.csv**: G4, G5 and G6 now have local_file = M2.mp4, file_start_sec = 0 and fps = 29.97. G4 and G6 also have first_serve_sec and game_end_sec.
- hitter_track_id: left blank on purpose, for the team to decide.

## Video resolution
M2.mp4, M4.mp4 and M5.mp4 as uploaded are **640x360**. All times are YouTube seconds, so they stay valid when you re-download the same video at 720p/1080p (as long as it's the full video, file_start_sec = 0).

| Game | Shots | Timed | Hand-verified | Usable |
|---|---|---|---|---|
| G4 | 532 | 527 | 527 | 475 |
| G5 | 374 | 0 | 0 | 0 |
| G6 | 530 | 530 | 183 | 490 |
| G7 | 512 | 512 | 20 | 430 |
| G8 | 537 | 537 | 0 | 480 |
| G9 | 614 | 614 | 0 | 518 |
| G10 | 280 | 280 | 0 | 233 |
