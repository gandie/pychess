# pychess

Some chess experiments using the python chess library.

Written for absolutely no reason but boredom.

## Playtest a trained model

```
python -m pychess.learning.play --model models\masked-from-to\masked\latest.json
```

Enter moves as SAN (`Nf3`) or UCI (`g1f3`). Enter `moves` to list legal moves
or `quit` to stop. The board is printed as UTF-8 chess symbols after each move.
The model plays White and the human plays Black by default; add
`--human-side white` to switch sides. Add `--stochastic` to sample from the
model policy.

# Contents

- lbchess-pieces : Try to place N pieces of a given Symbol on the board which do not attack each other. Used to solve the eight queens problem using backtracking
- lbchess-randomgame : See two players playing a completely random game.

`lbchess.engine` is still in development and has no executable yet. Check tests for usage examples but do not expect it to be smart, fast or in any other way useful.

# Reinforcement-learning experiment

Install the optional learning dependencies:

```
pip install -e '.[rl]'
```

Train a policy against a random legal opponent:

```
python -m pychess.learning.train --mode masked --timesteps 10000
```

Use multiple CPU workers for parallel rollout collection:

```
python -m pychess.learning.train --mode masked --timesteps 100000 --num-envs 4
```

Each worker produces `--n-steps` environment steps per PPO update. With four
workers and the default 256 steps, one update therefore collects 1,024
transitions. Policy optimization itself still runs on the selected
`--device` (CPU by default). Start with 2-4 workers; excessive worker counts
usually add process-communication overhead for this small environment.

The rollout/update defaults are tuned for CPU throughput: 16 workers, 8
PyTorch threads, 512-sample minibatches, and 4 PPO epochs. These can be
adjusted with `--num-envs`, `--torch-threads`, `--batch-size`, and
`--n-epochs`. The minibatch must divide `--n-steps × --num-envs`.

Each invocation creates a timestamped run directory below the selected output
root. Continue from the latest model for that mode, or select a specific saved
model:

```
python -m pychess.learning.train --mode masked --resume latest --timesteps 10000
python -m pychess.learning.train --mode masked --resume models/masked/20261208-150000 --timesteps 10000
```

Live training output reports completed games, wins, losses, draws, truncations,
win and legality rates, average agent moves, and rollout throughput. Use
`--rollout-log-interval 25` to reduce reporting frequency.

After training, the CLI evaluates three policies over the same episode seeds:
the learned policy deterministically, the learned policy stochastically, and a
random-legal baseline. By default each receives 200 games; adjust this with
`--eval-episodes`. Comparing all three is much more informative than treating a
raw win count as an absolute measure of progress.

## Curriculum sequence

The network shape remains fixed across stages, so a model can be resumed as the
position preset changes. A fresh unmasked legality experiment can follow:

```powershell
# 1. One simple opening family; reward valid actions directly.
python -m pychess.learning.train --mode unmasked --output-root models/curriculum `
  --starting-preset opening --max-episode-steps 20 `
  --legal-move-reward 0.1 --promotion-mode none --timesteps 500000

# 2. Longer opening trajectories.
python -m pychess.learning.train --mode unmasked --output-root models/curriculum `
  --resume latest --starting-preset opening --max-episode-steps 80 `
  --legal-move-reward 0.05 --promotion-mode queen-only --timesteps 500000

# 3. More varied middle-game boards.
python -m pychess.learning.train --mode unmasked --output-root models/curriculum `
  --resume latest --starting-preset middlegame --max-episode-steps 120 `
  --replay-preset opening --replay-probability 0.25 `
  --legal-move-reward 0.02 --timesteps 500000

# 4. Introduce endgames while replaying prior middle-game positions.
python -m pychess.learning.train --mode unmasked --output-root models/curriculum `
  --resume latest --starting-preset endgame --max-episode-steps 120 `
  --replay-preset middlegame --replay-probability 0.5 `
  --legal-move-reward 0.02 --timesteps 500000

# 5. Full games and the original legality reward.
python -m pychess.learning.train --mode unmasked --output-root models/curriculum `
  --resume latest --starting-preset full --max-episode-steps 200 `
  --legal-move-reward 0 --timesteps 1000000

# 6. Frozen-self-play generation for a masked model.
python -m pychess.learning.train --mode masked --action-mode from-to `
  --output-root models\masked-from-to --resume latest `
  --opponent-policy self --starting-preset full `
  --agent-color alternating `
  --max-episode-steps 200 --reward-mode outcome `
  --timesteps 1000000 --n-epochs 2
```

Self-play uses a frozen copy of the resumed checkpoint as the opponent.
With `--agent-color alternating`, each episode trains White or Black while the
opponent remains fixed for the entire run. Run the
same command again with `--resume latest` to create the next generation.
`--opponent-stochastic` samples Black's policy; deterministic play is the
default. To use a different snapshot, add `--opponent-model <path>`.

`--starting-preset` selects a small reproducible set of positions whose FEN
side to move is reconciled with the selected agent color by letting the
opponent make the opening move when necessary. Metrics include per-color game
counts plus mean and maximum longest-legal-action streaks, which
measure consecutive legal play better than aggregate legality alone.
`--promotion-mode` progressively permits no promotions, queen promotion only,
or every legal promotion. The network's action head remains unchanged so saved
models are compatible across stages.
`--replay-preset` mixes earlier positions into a new stage. Abruptly replacing
all opening/middlegame states with sparse endgames can cause catastrophic
forgetting, especially for an unmasked 20,480-action policy. Evaluation remains
on the new target preset only.

Evaluate an existing model without further training:

```
python -m pychess.learning.train --mode masked --resume latest --eval-only --eval-episodes 200
```

## Reduced legality action space

For a controlled comparison, `--action-mode from-to` replaces the 20,480-action
promotion-aware head with 4,096 `from-square × to-square` actions. Pawn
promotions are represented as queen promotions. `--streak-reward` adds an
increasing bonus for each consecutive legal move and resets after an illegal
attempt.

A good fresh-model baseline is:

```powershell
python -m pychess.learning.train `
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

Action-mode checkpoints are intentionally incompatible with the legacy
20,480-action checkpoints. Use a separate output root and do not omit
`--action-mode from-to` when resuming.

## Policy architectures

`--policy-architecture` selects one of:

- `small-mlp`: the original two-layer 64-unit flattened-board baseline;
- `large-mlp`: a larger 256/256/256 flattened-board network;
- `board-cnn`: a 3-block residual CNN operating on the 19 board planes,
  followed by 256- and 128-unit policy/value heads.

Architecture changes require a fresh model. Pass the same architecture flag
when resuming; the loader rejects a mismatch. A recommended board-CNN control
run against the random opponent is:

```powershell
python -m pychess.learning.train `
  --mode masked `
  --action-mode from-to `
  --policy-architecture board-cnn `
  --output-root models\board-cnn `
  --opponent-policy random `
  --agent-color alternating `
  --starting-preset full `
  --max-episode-steps 200 `
  --reward-mode outcome `
  --timesteps 5000000 `
  --num-envs 16 `
  --torch-threads 8 `
  --batch-size 512 `
  --n-epochs 2
```

For an otherwise comparable capacity-only comparison, replace `board-cnn`
with `large-mlp` and choose another output root.

## Stockfish curriculum

Stockfish is a later-stage opponent after random/self-play. Install or build a
Stockfish UCI executable locally, then point `--stockfish-path` to it. Skill
level, search time, depth, nodes, engine threads, and hash size are recorded in
each run.

Begin with a weak, low-latency opponent:

```powershell
python -m pychess.learning.train `
  --mode masked `
  --action-mode from-to `
  --policy-architecture board-cnn `
  --output-root models\board-cnn-stockfish `
  --resume <base-model-path-or-directory> `
  --opponent-policy stockfish `
  --stockfish-path "C:\engines\stockfish\stockfish.exe" `
  --stockfish-skill-level 0 `
  --stockfish-time-ms 10 `
  --stockfish-threads 1 `
  --stockfish-hash-mb 64 `
  --agent-color alternating `
  --starting-preset full `
  --max-episode-steps 200 `
  --reward-mode outcome `
  --timesteps 1000000 `
  --num-envs 4 `
  --batch-size 256 `
  --n-epochs 2
```

Advance only after evaluation shows sustained improvement. Example progression:

```powershell
--stockfish-skill-level 2  --stockfish-time-ms 25
--stockfish-skill-level 5  --stockfish-time-ms 50
--stockfish-skill-level 8  --stockfish-time-ms 100
```

Resume with the same `--policy-architecture` and `--action-mode`. Use 2-4
workers initially because each worker starts its own Stockfish process. Set
`--stockfish-time-ms 0` when using `--stockfish-depth` or
`--stockfish-nodes` as the primary search limit.

The `masked` mode uses `MaskablePPO`, which can only select legal moves. The
`unmasked` mode uses ordinary `PPO` and exposes the full 20,480-action space;
illegal attempts receive a penalty without changing the board. Both modes
record legal-action rate and separate win, loss, draw, and truncation counts.
Add `--reward-mode outcome` to disable the small material-gain reward.

The prototype intentionally keeps the environment, training algorithm, and
measurements separate. This makes it possible to compare what legality masking
provides for free before experimenting with self-play.

# Installation

```
python setup.py install
```

# Development

For development / testing install `dev_requirements.txt` using pip:

```
pip install -r dev_requirements.txt
```

Now you can call `tox` to run tests, check `tox.ini` for settings

# Links

- [python-chess](https://python-chess.readthedocs.io/en/latest/)
