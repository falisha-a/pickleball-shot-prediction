# Shot timestamps from the 1080p game clips (Claude, 2026-12-09)

contact_sec is in YouTube seconds (clip time + file_start_sec). Shots tagged CHECK in notes need a look.

| Game | Status | How |
|---|---|---|
| G4 | 527/532 timed | Siyona's frame taps (unchanged) |
| G6 | 518/530 timed | Rallies 1-18: taps. Rallies 19-41: each serve is found from video (all players stand still, then start moving), then sound places the shots. Rally 28 flagged (no play seen at its serve). Two rallies were not placed. |
| G5 | 357/374, LOW confidence | No log times exist for G5. The first serve was checked by eye (1314.0 s). The other rallies were matched to the video serves by shot count only. The same blind test on G4 shifted rallies, so treat G5 as unverified. |
| G7, G10 | 474/512 and 258/280 timed, medium confidence | This camera shows the server in close-up and cuts to the wide view right at the serve. Rallies matched to those cuts by log times; serve = hit sound nearest the cut (rule checked by eye on 7 rallies, within about 0.5 s); other shots by sound. |
| G11, G12 | not done | Handheld side camera, far players tiny, no scoreboard; warm-up runs straight into play so I couldn't find the first serve by eye. |
| G14 | 341/382 timed, LOW confidence | First serve checked by eye (36299.4 s). Replays and ads are cut into the clip; a spot check found 1 of 3 later serves right. |
| G8, G9 | waiting for the uploads | |

How accurate it is (G6 rallies 1-18 run blind, then compared with the taps):
- Sound only: median error 1.2 s, 23% of shots within 0.2 s.
- With the serves found from video: median error 0.11 s, 58% within 0.2 s, 70% within 0.5 s.
- With the serves tapped: 70% of shots within 0.2 s.

scripts/: fill_vis.py is fill_timestamps.py with --serve-onsets (one video serve time per rally). still.py finds the serve times. far_hd.py and pose_hd.py detect the players. rallydp.py matches rallies to serves.

## Running it (per game, from pkl/)
1. Players: `python3 vision_align/pose_hd.py clips/G6.mp4 0 <clip_len> hd/G6_pose.npz 10 960` and `python3 vision_align/far_hd.py clips/G6.mp4 0 <clip_len> hd/G6_far.npz 10` (for the M4 camera, set `CROP=560,1440,150,650`).
2. Serve times: `still.signal(...)` then `still.onsets2(...)` gives an .npy of YouTube seconds. For M4, use `cuts.cut_events` instead (needs thumbs/M4_thumbs.npz).
3. One serve per rally: `python3 vision_align/mkwin.py shots.csv G6 hd/G6_onsets.npy <first_serve> <game_end> hd/G6_win.npy`
4. Shots: `python3 vision_align/fill_vis.py --video clips/G6.mp4 --game G6 --file-start 2120 --first-serve <s> --game-end <s> --hit-model models/hit_model.joblib --serve-onsets hd/G6_win.npy`
5. Check against taps: `python3 vision_align/evaltaps.py shots.csv G6`
