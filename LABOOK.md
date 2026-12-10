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
