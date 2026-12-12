# Chess learning lab book

## 2026-12-10: Unmasked action-space and reward comparison

### Runs

- 20,480-action baseline:
  `models/long-run/unmasked/20261209-184119`
- 4,096-action from-to comparison:
  `models/from-to/unmasked/20261210-054054`

The from-to run resumed an earlier from-to checkpoint and had accumulated
10,002,432 timesteps.

### Observations

| Metric | 20,480 actions | 4,096 from-to actions |
| --- | ---: | ---: |
| Training samples | 20,000,768 | 5,001,216 in latest run / 10,002,432 total |
| Training legal-action rate | 26.40% | 31.72% |
| Stochastic evaluation legal-action rate | 27.24% | 34.17% |
| Deterministic evaluation legal-action rate | 0.00% | 0.00% |
| Mean stochastic legal streak | 3.89 | 4.67 |
| Longest stochastic legal streak | 14 | 12 |

For the 4,096-action model, the deterministic policy selected `f3g1` in all
three opening presets. That move was illegal in all three positions. Its
probability was approximately 45.34%; legal opening move `g1f3` was the
second-most probable action at approximately 37.60%.

The resulting output distributions were effectively identical for the three
different opening observations. The measured policy entropy at each tested
position was approximately 1.27.

### Interpretation

Reducing the action space and adding a consecutive-legal streak reward improved
stochastic legality and average legal sequences. They did not fix deterministic
collapse.

The policy appears to be learning an action-frequency distribution more than a
state-dependent legality function. PPO's stochastic exploration can find some
legal moves under that distribution, while deterministic selection repeatedly
uses one illegal global preference.

This is a result about this architecture, reward, observation, and training
budget; it does not establish that PPO cannot learn chess.

### Next hypotheses

1. Use a single fixed starting FEN before varying opening states.
2. Test a board-oriented CNN feature extractor instead of flattening the board
   into an MLP.
3. Pretrain the 4,096-action policy with supervised board/legal-action examples
   before PPO to test whether the representation can encode legality.
4. Compare masked and unmasked action modes under otherwise identical settings.

## Model architecture and opponent strength

The observed memorized opening trajectories suggest that adding more random
games is not sufficient. The next controlled architecture comparison is:

- original small flattened MLP (`64, 64`);
- enlarged flattened MLP (`256, 256, 256`);
- residual board CNN over the 19 spatial board planes.

The CNN is a hypothesis about representation, not an assumed performance
guarantee. Its main question is whether explicit local board geometry improves
continuation beyond memorized opening action sequences.

After random-opponent and frozen-self-play stages, use Stockfish as a
progressively stronger opponent. Start at low skill and short search time, and
raise strength only when a fixed evaluation protocol improves. Stockfish
settings and executable path are recorded with each run, so generations remain
reproducible.

The intended opponent curriculum is:

1. random legal moves;
2. frozen self-play, alternating White and Black;
3. Stockfish skill 0 at roughly 10 ms;
4. Stockfish skill 2 at roughly 25 ms;
5. continue increasing skill/time only after the learner beats or sustains
   results at the current level.

## Frozen-opponent self-play

After a masked model reliably defeats the random opponent, training can move to
generational self-play. The learner alternates between White and Black from the
latest checkpoint while an independent frozen copy of the same checkpoint
plays the other side. A subsequent run advances the learner and refreshes the
frozen opponent from the new `latest` checkpoint.

This deliberately avoids updating both players inside one rollout. It is more
stable for PPO and makes the opponent used by each experiment reproducible.
Per-color game counts verify that the learner receives defensive Black
positions as well as attacking White positions.

### Reproduction command

```powershell
.\venv\Scripts\python.exe -m pychess.learning.train `
  --mode unmasked `
  --action-mode from-to `
  --output-root models\from-to `
  --starting-preset opening `
  --max-episode-steps 80 `
  --legal-move-reward 0.02 `
  --streak-reward 0.01 `
  --promotion-mode queen-only `
  --timesteps 5000000 `
  --num-envs 16 `
  --torch-threads 8 `
  --batch-size 512 `
  --n-epochs 2 `
  --eval-episodes 500
```
