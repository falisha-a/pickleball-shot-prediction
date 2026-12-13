# Verified shot times: G35 and G22

The shot contact times in this folder were checked by hand against the video. `pkl/shots.csv` and `pkl/games.csv` are **not** changed by anything here.

| file | what it is |
|---|---|
| `G35_shots.csv` | all 604 logged G35 shots, each with a contact time and a usable flag |
| `G22_shots.csv` | all 365 logged G22 shots, each with a contact time and a usable flag |
| `G35_usable.srt` | subtitles for `pkl/clips/G35.mp4`. The clip starts at YouTube 0 s, so the clip time is the YouTube time |
| `G22_usable.srt` | subtitles for `pkl/clips/G22.mp4`, in clip time. Clip time = YouTube time − 10676 s |

Each subtitle starts 0.1 s before contact and runs for 0.7 s. It shows `R<rally> S<shot> <player>` and the label (USABLE / UNUSABLE / LEFT OUT / UNVERIFIED). `FIXED` means the serve and return of that rally were set by hand from the frames.

## Columns

- `shot_id`, `game_id`, `rally_nbr`, `shot_nbr`, `player_id`: same values as in `pkl/shots.csv`
- `hitter_side`: `near` or `far` court side of the hitter. G35 only; left blank for G22, which is TV broadcast footage with no side info
- `shot_type`: the logged shot type (`shot_type_orig`)
- `loc_x`, `loc_y`: the logged shot location, copied unchanged
- `contact_sec`: when the ball is hit, in **YouTube seconds** (the same format as Maia's `run_shot_pose.py`). Blank if no time could be set
- `align_method`: how `contact_sec` was set:
  - `frame`: set by hand from the video frames (serves and returns of the hand-set rallies)
  - `pop`: the hit sound found in the audio, shifted −0.09 s to correct the audio lag
  - `interp`: no clear hit sound, so the time is placed between the shots around it
  - `none`: no time
- `serve_return_hand_set`: 1 if this rally's serve and return were set from frames
- `usable`: 1 means use this shot for pose. 0 means skip it
- `reason`: why `usable` = 0 (`hitter not in frame`, `cut at frame edge`, `arms/shoulders not found`, `camera cut / players missing`, `timing doubtful`, `unverified time`, `no time`)

## How usable was decided

A shot is usable when, at contact, the hitter's shoulders and at least one wrist are visible with pose confidence > 0.5 and the hitter is not cut off at the frame edge. A shot is also excluded (`timing doubtful`) when it was placed by sound and its gap to the next shot is under 0.45 s or over 3 s.

Falisha watched this version of G35 and approved it. A later rule, which matched hitters to within 5 ft of the charted spot, was **not** used. It picked the wrong players and let a feed between points through.

## Counts

| game | shots | usable | not usable |
|---|---|---|---|
| G35 | 604 | 243 | 196 hitter off screen, 47 cut at edge, 1 arms not found, 57 timing doubtful, 60 unverified time |
| G22 | 365 | 116 | 20 camera cut, 4 arms not found, 13 timing doubtful, 6 no time, 206 unverified time |

## Known limits

- **G35, R64–R71, not verified**: the times in these rallies could not be confirmed on the frames, so every shot in them has usable = 0. The same goes for shots S16307–S16309 (R13) and S16384–S16385 (R22). Those shots have the same or out-of-order times, so ignore their `contact_sec`.
- **G22, only 11 of 33 rallies kept**: R1, 2, 3, 4, 5, 8, 9, 14, 15, 16 and 17.
  - In R6, R7 and R10–R13 the logged shot counts don't match the rallies on video.
  - From R18 on, ad breaks and replays hide the points.
  - Every shot in a rally that was not kept is `unverified time`.
- **G22 serve times**: about half of the G22 serves made no hit sound, so they were placed from the frames only (about ±0.15 s).
- **R1 S2–S3 in G22**: these two shots have the same time, and S3 is marked `timing doubtful`.
