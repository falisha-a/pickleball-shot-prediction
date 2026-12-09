Shot labeling by tap usage:
I'd start with G6, since it's already set up and your 10 measured times are loaded.

## 1. Start the tool

From a terminal in `d:\pkl`:
```
python tap_label.py --video M2.mp4 --game G6
```
Use `M2.mp4` instead of the set clips. Its times are already YouTube times, so you don't need `--file-start`, and it has a constant frame rate.

A separate window opens, paused at about 2159 s, just after the last of your 10 measured shots. **Click the video window** so your key presses go to it and not to VS Code. The top line says what to tap next, e.g. `NEXT: rally 1 shot 11/28 ...`.

## 2. Tapping a rally

1. Press `p` to play. It starts at 0.5× speed; `[` and `]` change it.
2. Press **SPACE the moment the paddle meets the ball**, every hit, serve included. Don't tap the bounces before the serve.
3. Check the green message after each tap:
   - `snapped +0.03s` (anything under about 0.10 s) means it found the hit sound. Keep going.
   - `no sound near the tap`, or a big snap, means it may be wrong. Press `u` to undo; it pauses 1.5 s before that shot. Step to the contact frame with `,` and `.`, then press SPACE. That stores the exact frame.
4. If a hit happens off screen, or during the side-camera view where you can't see contact, press `x` for that shot. If the whole rest of the rally can't be seen, press `r`.
5. Between rallies, skip ahead with `l` (+2 s) or `L` (+10 s) to get past the walking and replays. `j` and `J` go back.

Watch the overlay as you go. If the next shot it shows (player or shot type) doesn't match what you see, a shot was probably skipped. Undo back to where they matched and use `x` for the shot the log has but you can't see.

## 3. Breaks and finishing

- Labels save after every key press. Press `q` (or close the window) whenever you want. Running the same command again picks up where you stopped.
- When you quit, the labels are also copied into `shots.csv` (backup: `shots.csv.bak`).
- Don't use `g` (jump to the estimated time) for G6. Those estimates come from the old run and are wrong after rally 3.

G6 is 530 shots, so expect a bit under an hour of playback at 0.5×, plus fixes. It's fine to split it across sittings.

## 4. G4 and G5

These games are also in `M2.mp4`, and nothing has been labelled yet, so give a start time:
```
python tap_label.py --video M2.mp4 --game G4 --start 66.7
python tap_label.py --video M2.mp4 --game G5 --start 1304.8
```
Those are where your `M2S1` and `M2S2` clips begin. Press `p` and fast-forward with `L` to the first serve. After the first label, the tool resumes from your last label on its own.

## 5. After 2–3 games

```
python train_hit_model.py
```
It needs at least 20 labelled hits to train; aim for 300 or more. Then compare the model's "average precision" with the "loudness alone" line it prints.