import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union

import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from sb3_contrib import MaskablePPO

from pychess.learning.chess_env import ChessLearningEnv


class LearningMetricsCallback(BaseCallback):
    """Collect legality and episode outcomes during one training run."""

    def __init__(self, log_interval: int = 10) -> None:
        super().__init__()
        if log_interval < 1:
            raise ValueError('log_interval must be at least 1')
        self.log_interval = log_interval
        self.started_at = time.monotonic()
        self.attempts = 0
        self.legal_actions = 0
        self.illegal_actions = 0
        self.agent_moves = 0
        self.outcomes = {
            'win': 0,
            'loss': 0,
            'draw': 0,
            'truncated': 0,
        }

    def _on_step(self) -> bool:
        infos = self.locals.get('infos', ())
        for info in infos:
            self.attempts += 1
            if info.get('legal_action'):
                self.legal_actions += 1
            else:
                self.illegal_actions += 1
            outcome = info.get('episode_outcome')
            if outcome is not None:
                self.outcomes[outcome] += 1
                self.agent_moves += info.get('agent_moves', 0)
                if self.games_played % self.log_interval == 0:
                    self._print_progress()
        return True

    @property
    def games_played(self) -> int:
        return sum(self.outcomes.values())

    def _print_progress(self) -> None:
        elapsed = max(time.monotonic() - self.started_at, 1e-9)
        games = self.games_played
        print(
            (
                '[rollout] steps={steps} games={games} '
                'W={wins} L={losses} D={draws} T={truncated} '
                'win_rate={win_rate:.1%} legal={legal_rate:.2%} '
                'moves/game={moves:.1f} steps/s={throughput:.0f}'
            ).format(
                steps=self.num_timesteps,
                games=games,
                wins=self.outcomes['win'],
                losses=self.outcomes['loss'],
                draws=self.outcomes['draw'],
                truncated=self.outcomes['truncated'],
                win_rate=self.outcomes['win'] / games,
                legal_rate=self.legal_actions / self.attempts,
                moves=self.agent_moves / games,
                throughput=self.num_timesteps / elapsed,
            ),
            flush=True,
        )

    def summary(self) -> Dict[str, Any]:
        rate = self.legal_actions / self.attempts if self.attempts else 0.0
        games = self.games_played
        return {
            'attempts': self.attempts,
            'legal_actions': self.legal_actions,
            'illegal_actions': self.illegal_actions,
            'legal_action_rate': rate,
            'games_played': games,
            'mean_agent_moves': self.agent_moves / games if games else 0.0,
            'win_rate': self.outcomes['win'] / games if games else 0.0,
            'loss_rate': self.outcomes['loss'] / games if games else 0.0,
            'draw_rate': self.outcomes['draw'] / games if games else 0.0,
            'truncation_rate': (
                self.outcomes['truncated'] / games if games else 0.0
            ),
            'episodes': self.outcomes,
        }


def create_training_environment(
    mask_legal_moves: bool,
    max_steps: int,
    reward_mode: str,
) -> Monitor:
    return Monitor(
        ChessLearningEnv(
            mask_legal_moves=mask_legal_moves,
            max_steps=max_steps,
            reward_mode=reward_mode,
        )
    )


def create_vector_environment(
    num_envs: int,
    mask_legal_moves: bool,
    max_steps: int,
    reward_mode: str,
) -> Union[DummyVecEnv, SubprocVecEnv]:
    if num_envs < 1:
        raise ValueError('num_envs must be at least 1')

    factory = partial(
        create_training_environment,
        mask_legal_moves,
        max_steps,
        reward_mode,
    )
    factories = [factory for _ in range(num_envs)]
    if num_envs == 1:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories)


def evaluate(
    model: Any,
    mode: str,
    seed: int,
    episodes: int,
    max_steps: int,
    reward_mode: str,
    deterministic: bool = True,
    random_legal: bool = False,
) -> Dict[str, Any]:
    env = ChessLearningEnv(
        mask_legal_moves=mode == 'masked',
        max_steps=max_steps,
        reward_mode=reward_mode,
    )
    outcomes = {
        'win': 0,
        'loss': 0,
        'draw': 0,
        'truncated': 0,
    }
    attempts = 0
    legal_actions = 0
    reward_total = 0.0

    for episode in range(episodes):
        agent_random = np.random.default_rng(seed + episode)
        observation, _ = env.reset(seed=seed + episode)
        finished = False
        while not finished:
            action_masks = env.action_masks()
            if random_legal:
                legal_action_indices = np.flatnonzero(action_masks)
                action = int(agent_random.choice(legal_action_indices))
            elif mode == 'masked':
                action, _ = model.predict(
                    observation,
                    deterministic=deterministic,
                    action_masks=action_masks,
                )
            else:
                action, _ = model.predict(
                    observation,
                    deterministic=deterministic,
                )
            observation, reward, terminated, truncated, info = env.step(
                int(action)
            )
            attempts += 1
            legal_actions += int(info['legal_action'])
            reward_total += reward
            finished = terminated or truncated
        outcomes[info['episode_outcome']] += 1

    return {
        'episodes': outcomes,
        'attempts': attempts,
        'legal_actions': legal_actions,
        'illegal_actions': attempts - legal_actions,
        'legal_action_rate': (
            legal_actions / attempts if attempts else 0.0
        ),
        'mean_reward': reward_total / episodes if episodes else 0.0,
    }


def evaluate_suite(
    model: Any,
    mode: str,
    seed: int,
    episodes: int,
    max_steps: int,
    reward_mode: str,
) -> Dict[str, Any]:
    evaluation = {
        'seed': seed,
        'episodes_per_policy': episodes,
        'deterministic': evaluate(
            model,
            mode,
            seed,
            episodes,
            max_steps,
            reward_mode,
            deterministic=True,
        ),
        'stochastic': evaluate(
            model,
            mode,
            seed,
            episodes,
            max_steps,
            reward_mode,
            deterministic=False,
        ),
        'random_legal': evaluate(
            model,
            mode,
            seed,
            episodes,
            max_steps,
            reward_mode,
            random_legal=True,
        ),
    }
    baseline_wins = evaluation['random_legal']['episodes']['win']
    baseline_losses = evaluation['random_legal']['episodes']['loss']
    baseline_decisive = baseline_wins + baseline_losses
    evaluation['comparison'] = {
        'random_legal_win_rate': baseline_wins / episodes if episodes else 0.0,
        'random_legal_loss_rate': (
            baseline_losses / episodes if episodes else 0.0
        ),
        'random_legal_decisive_rate': (
            baseline_decisive / episodes if episodes else 0.0
        ),
    }
    return evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Train a small policy to play a random chess opponent.',
    )
    parser.add_argument(
        '--mode',
        choices=('masked', 'unmasked'),
        default='masked',
    )
    parser.add_argument(
        '--reward-mode',
        choices=('outcome', 'material'),
        default='material',
    )
    parser.add_argument('--timesteps', type=int, default=10000)
    parser.add_argument('--n-steps', type=int, default=256)
    parser.add_argument(
        '--num-envs',
        type=int,
        default=1,
        help='Number of chess environments collecting rollouts in parallel',
    )
    parser.add_argument(
        '--torch-threads',
        type=int,
        default=1,
        help='CPU threads used by PyTorch for policy optimization',
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-episode-steps', type=int, default=200)
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=200,
        help='Games evaluated per policy and for the random-legal baseline',
    )
    parser.add_argument(
        '--rollout-log-interval',
        type=int,
        default=10,
        help='Print live training statistics every N completed games',
    )
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument(
        '--output-root',
        type=Path,
        default=Path('models'),
    )
    parser.add_argument(
        '--resume',
        type=Path,
        help=(
            'Model path to continue, or "latest" for the newest run in the '
            'selected mode'
        ),
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Evaluate a resumed model without additional training',
    )
    return parser


def resolve_model_path(
    resume: Path,
    output_root: Path,
    mode: str,
) -> Path:
    if str(resume) == 'latest':
        latest_path = output_root / mode / 'latest.json'
        if not latest_path.exists():
            raise FileNotFoundError(
                'no latest {} model found at {}'.format(mode, latest_path)
            )
        latest = json.loads(latest_path.read_text(encoding='utf-8'))
        resume = Path(latest['model'])

    if resume.is_dir():
        resume = resume / 'model.zip'
    if not resume.exists() and resume.suffix != '.zip':
        resume = resume.with_suffix('.zip')
    if not resume.exists():
        raise FileNotFoundError('model not found: {}'.format(resume))
    return resume


def create_run_directory(output_root: Path, mode: str) -> Path:
    mode_root = output_root / mode
    mode_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
    run_directory = mode_root / timestamp
    suffix = 2
    while run_directory.exists():
        run_directory = mode_root / '{}-{}'.format(timestamp, suffix)
        suffix += 1
    run_directory.mkdir()
    return run_directory


def write_latest(run_directory: Path, model_path: Path) -> None:
    latest_path = run_directory.parent / 'latest.json'
    latest_path.write_text(
        json.dumps(
            {
                'run_directory': str(run_directory.resolve()),
                'model': str(model_path.resolve()),
            },
            indent=2,
        ) + '\n',
        encoding='utf-8',
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.eval_only and not args.resume:
        raise ValueError('--eval-only requires --resume')
    if args.torch_threads < 1:
        raise ValueError('torch_threads must be at least 1')
    torch.set_num_threads(args.torch_threads)
    environment = create_vector_environment(
        num_envs=args.num_envs,
        mask_legal_moves=args.mode == 'masked',
        max_steps=args.max_episode_steps,
        reward_mode=args.reward_mode,
    )
    algorithm = MaskablePPO if args.mode == 'masked' else PPO
    resumed_from: Optional[Union[str, Path]] = None
    if args.resume:
        resumed_model = resolve_model_path(
            args.resume,
            args.output_root,
            args.mode,
        )
        model = algorithm.load(resumed_model, env=environment)
        resumed_from = resumed_model
    else:
        model = algorithm(
            'MlpPolicy',
            environment,
            n_steps=args.n_steps,
            batch_size=64,
            seed=args.seed,
            device=args.device,
            policy_kwargs={'net_arch': [64, 64]},
            verbose=1,
        )

    callback = LearningMetricsCallback(args.rollout_log_interval)
    if not args.eval_only:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            reset_num_timesteps=args.resume is None,
        )

    run_directory = create_run_directory(args.output_root, args.mode)
    model_path = run_directory / 'model.zip'
    model.save(model_path)
    evaluation = evaluate_suite(
        model,
        mode=args.mode,
        seed=args.seed + 100000,
        episodes=args.eval_episodes,
        max_steps=args.max_episode_steps,
        reward_mode=args.reward_mode,
    )
    summary = {
        'algorithm': algorithm.__name__,
        'mode': args.mode,
        'reward_mode': args.reward_mode,
        'timesteps': 0 if args.eval_only else args.timesteps,
        'num_envs': args.num_envs,
        'rollout_steps_per_update': args.n_steps * args.num_envs,
        'torch_threads': args.torch_threads,
        'device': args.device,
        'seed': args.seed,
        'total_timesteps': model.num_timesteps,
        'resumed_from': str(resumed_from) if resumed_from else None,
        'training': callback.summary(),
        'evaluation': evaluation,
    }
    config_path = run_directory / 'config.json'
    config_path.write_text(
        json.dumps(vars(args), default=str, indent=2) + '\n',
        encoding='utf-8',
    )
    metrics_path = run_directory / 'metrics.json'
    metrics_path.write_text(
        json.dumps(summary, indent=2) + '\n',
        encoding='utf-8',
    )
    write_latest(run_directory, model_path)
    print(json.dumps(summary, indent=2))
    print('Run saved to {}'.format(run_directory))
    environment.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
