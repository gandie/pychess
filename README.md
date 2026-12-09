# pychess

Some chess experiments using the python chess library.

Written for absolutely no reason but boredom.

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

Evaluate an existing model without further training:

```
python -m pychess.learning.train --mode masked --resume latest --eval-only --eval-episodes 200
```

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
