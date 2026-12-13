# Zone models: specs and findings

Last updated 2026-12-13. Two models live in `scripts/`:

| Script | Question it answers | Inputs | Data |
|---|---|---|---|
| `zone_model.py` ("charted model") | Which of 6 zones will the **next hit come from**? | Charted shot data only (no video) | ~292k shots, 768 matches |
| `zone_pose_model.py` | Which third (left / middle / right) will the **next hit come from**, and does pose help? | Charted model output + hitter pose at contact | 207 shots, G35 + G22 |

## Important: what "zone" means here

**The target is where the next player hits the ball from, NOT where the ball lands.** The zone is built from
`next_loc_x` / `next_loc_y` in `pkl/shot.csv`, which is the court position of the *next* shot's contact. In the
report, call it the **"next contact zone"** (or "where the return comes from"), never "landing zone".

- Neither dataset has bounce or landing positions. `pkl/shot.csv` only has `loc_x, loc_y, next_loc_x, next_loc_y`
  (hit positions), and Maia's pose files track players, not the ball. A landing-zone model would need new bounce
  labels (hand-clicked or from ball tracking).
- How close is it to landing? Left / middle / right is usually the same third the ball lands in. Depth differs more:
  volleys are hit before the bounce, so a ball volleyed at the kitchen line may have been heading deep.
- Serves and returns must bounce before the next hit (two-bounce rule), so for shots 1 and 2 the next contact is
  within a few feet of the landing spot.

## Model 1: charted zone model (`scripts/zone_model.py`)

```
python scripts/zone_model.py                   # kitchen/deep boundary 7 ft (default)
python scripts/zone_model.py --net-cutoff 11   # boundary 11 ft
```

**Target.** 6 zones = left / middle / right third of the 20 ft court width × kitchen / deep. "Kitchen" means the next
contact is within `--net-cutoff` ft of the net (default 7 ft = the non-volley line). Spots outside the lines go to the
nearest zone. Coordinates are in the charted frame (each hitter's own side, y = distance from the net).

**Data.** `pkl/shot.csv`, `rally.csv`, `game.csv`, `player.csv`: 304,649 shots, of which 292,402 have a next hit
(the last shot of a rally has none). 768 matches. No video needed.

**Features (47), all known at the moment of contact:**
- the hitter's position (`loc_x`, `loc_y`) and shot number in the rally
- the previous 4 shots: position and shot type of each, plus position differences between them
- where each of the 4 players (hitter, partner, both opponents) last hit from, and how many shots ago
- hitter on the right or left side of their team
- handedness, gender and doubles DUPR of all 4 players; the game's skill level

The type of the shot being hit is deliberately **left out**. Its definition depends on where the opponents stand
(e.g. Dink vs Repel), so it would leak part of the answer. `--with-shot-type` adds it back (not measured yet).

**Model.** scikit-learn `HistGradientBoostingClassifier`: max_iter 400 with early stopping (stopped at 197),
learning_rate 0.08, max_leaf_nodes 31, min_samples_leaf 100, l2 1.0, max_features 0.5, random_state 0.

**Split.** By match, so no match is in two splits. Test = our 6 aligned games (G22, G28, G30, G35, G36, G37)
plus a random 15% of the other matches; validation = another 15%; train = the rest. The same player can show up in
several matches.

**Baseline.** The most common zone for that shot number (1, 2, 3, 4+) in the training matches.

### Results: 7 ft boundary (default)

| Eval set | Shots | n | Baseline acc | Model acc | Model top-2 | Model macro F1 |
|---|---|---|---|---|---|---|
| Validation | all | 43,908 | 29.1% | 40.9% | 63.2% | 0.303 |
| Test | all | 53,702 | 28.3% | **41.2%** | 63.7% | 0.306 |
| Test | shot 3+ | 40,224 | 22.9% | 32.7% | 55.8% | 0.261 |
| Our 6 games | all | 2,581 | 26.5% | 40.7% | 62.8% | 0.338 |
| Our 6 games | shot 3+ | 2,086 | 22.3% | 34.4% | 56.6% | 0.295 |

Chance with 6 zones is 16.7%. Per game (none trained on): G22 29.6%, G28 47.5%, G30 49.5%, G35 40.4%,
G36 38.2%, G37 38.4%.

Recall per true zone (test set): left-deep 61%, right-deep 59%, middle-deep 23%, right-kitchen 23%,
left-kitchen 10%, middle-kitchen 9%. The model mostly predicts the two deep corners; kitchen zones are rarely
predicted correctly. Only 22% of next contacts are within 7 ft of the net.

### Results: 11 ft boundary (`--net-cutoff 11`)

At 11 ft, 56% of next contacts count as "kitchen", so the classes are more balanced.

| Eval set | Shots | n | Baseline acc | Model acc | Model top-2 | Model macro F1 |
|---|---|---|---|---|---|---|
| Test | all | 53,702 | 32.6% | **45.7%** | 71.2% | 0.447 |
| Test | shot 3+ | 40,224 | 28.8% | 38.7% | 65.9% | 0.316 |
| Our 6 games | all | 2,581 | 39.2% | 47.2% | 73.0% | 0.462 |

Per game: G22 44.9%, G28 51.0%, G30 50.5%, G35 46.4%, G36 46.4%, G37 44.9%.

## Model 2: pose test, left / middle / right (`scripts/zone_pose_model.py`)

```
python scripts/zone_pose_model.py   # needs outputs/zone_model/ from Model 1 and ~/Downloads/zone_handoff_v4.zip
```

**Question.** Does the hitter's body at contact (from video) improve the prediction of which third the next hit
comes from? Same "next contact" target as above, sides only (depth dropped).

**Data.** Maia's `zone_handoff_v4.zip` (read in place, not unzipped): `G35_given_sides` (hitter side from Falisha's
labels, 154 kept shots) and `G22` (pipeline sides, 57 kept shots). After dropping shots with no next hit: **207
shots** (151 G35, 56 G22), all with pose at contact. Classes are balanced: left 69, middle 66, right 72.

**Pose features (~25).** YOLO11 pose keypoints of the hitter at the frame nearest contact (within 0.1 s),
normalised by torso length, with x turned into the hitter's own left/right: shoulder line, hip line, twist, both
wrists, elbows and nose relative to the shoulders, swing direction of the faster wrist over ±2 frames, plus the
hitter's court position from pose. Screen left/right is mirrored between the two games' cameras; the script picks
each game's orientation from the sign that best matches the charted `loc_x`.

Sanity check: pose court positions vs charted hit positions differ by about 3 ft in G35 and 5 to 8 ft in G22.
G22 uses the broadcast camera, which zooms and pans, so its court positions are approximate.

**Models.** Majority class | charted model (Model 1's 6-zone probabilities summed into 3; it never trained on G35 or
G22) | pose only | charted + pose. The last two are logistic regression on standardised features (C = 0.3).

**Eval.** 5-fold cross-validation grouped by rally, repeated over 10 seeds, all models on the same shots; plus
train on one game, test on the other.

### Results

| Model | Accuracy (all, n=207) | ± sd over seeds | Macro F1 | G35 | G22 |
|---|---|---|---|---|---|
| Majority class | 27.6% | 3.7 | 0.215 | 27.3% | 28.4% |
| **Charted model** | **50.7%** | 0 | 0.487 | 49.7% | 53.6% |
| Pose only | 35.4% | 1.4 | 0.348 | 36.0% | 33.8% |
| Charted + pose | 42.7% | 1.7 | 0.424 | 43.0% | 41.6% |

Train on one game, test on the other:

| Train → test | Majority | Charted | Pose only | Charted + pose |
|---|---|---|---|---|
| G35 → G22 (n=56) | 26.8% | 53.6% | 39.3% | 44.6% |
| G22 → G35 (n=151) | 33.8% | 49.7% | 36.4% | 41.1% |

Stronger regularisation (C = 0.1, 0.03) gave the same picture: charted + pose 41 to 43%.

**Strongest pose features** (pose-only model): elbow height, hip width (how square the hips are to the camera),
vertical swing direction, head turn (nose left/right), and the hitter's distance from the net.

## Findings

1. **The charted model beats the baseline by about 13 points**: 41% vs 28% on 6 zones (7 ft), 46% vs 33% at 11 ft.
   Top-2 accuracy is 64 to 71%.
2. **It gets the direction (left / middle / right) right about half the time**: 51% vs 28% for the majority class
   on the 207 pose shots.
3. **Late-rally shots are harder**: from shot 3 on, accuracy drops to 33% (7 ft) / 39% (11 ft). Early shots are
   predictable from the serve/return structure.
4. **Kitchen zones are the weak spot**: recall 9 to 23% vs about 60% for the deep corners at 7 ft.
5. **Pose carries some signal on its own** (35% vs 28%) but **does not improve on the charted model yet**: adding
   it drops accuracy from 51% to 43%. 207 shots are too few to learn about 25 pose features on top of a model
   trained on 290k shots. The model over-fits the extra features.
6. G22 is the hardest game for the charted model at 7 ft (30%). It has the least reliable video geometry too.

## Limitations

- **Target is next contact, not landing.** See the top of this file.
- **Pose data is small**: 207 shots from 2 games, skewed to near-side hitters in G35 (119 near vs 35 far). G22
  sides come from the pipeline's guess, not hand labels.
- Pose only covers the hitter. The opponents' current positions on video are not used yet; the charted model only
  knows where they *last hit from*.
- Test players can also appear in training matches (split is by match, not by player).
- `outputs/` is gitignored, so the numbers above are the record. `model.joblib` was saved with scikit-learn 1.9.1.

## Possible next steps

- Label ball bounces for the pose shots to get a true landing zone.
- Run pose on more games so a pose model has thousands of shots, not 207.
- Add opponents' video positions at contact, and use only a few pose features (e.g. swing direction, hip angle) on
  top of the charted probabilities.
- Measure `--with-shot-type` to show how much the shot label leaks.

## Output files (not in git)

- `outputs/zone_model/` (7 ft) and `outputs/zone_model_cutoff11/`: `results.csv`, `per_game.csv`,
  `confusion_test.csv`, `our_games_predictions.csv`, `model.joblib`
- `outputs/zone_pose_model/`: `results.csv`, `cross_game.csv`, `coefficients.csv`, `shots.csv`
