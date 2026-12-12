import argparse
from datetime import datetime
from functools import partial
import json
import os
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
from pychess.learning.architecture import (
    ChessBoardExtractor,
    policy_kwargs,
)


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
        self.longest_legal_streak = 0
        self.total_longest_legal_streaks = 0
        self.outcomes = {
            'win': 0,
            'loss': 0,
            'draw': 0,
            'truncated': 0,
        }
        self.color_games = {
            'white': 0,
            'black': 0,
        }
        self.color_outcomes = {
            color: {
                'win': 0,
                'loss': 0,
                'draw': 0,
                'truncated': 0,
            }
            for color in ('white', 'black')
        }
        self.rollout_seconds = 0.0
        self.update_seconds = 0.0
        self._phase_started_at: Optional[float] = None
        self._waiting_for_update = False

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
                agent_color = info['agent_color']
                self.color_games[agent_color] += 1
                self.color_outcomes[agent_color][outcome] += 1
                self.agent_moves += info.get('agent_moves', 0)
                streak = info.get('longest_legal_streak', 0)
                self.total_longest_legal_streaks += streak
                self.longest_legal_streak = max(
                    self.longest_legal_streak,
                    streak,
                )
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
                'white={white_games} black={black_games} '
                'win_rate={win_rate:.1%} legal={legal_rate:.2%} '
                'moves/game={moves:.1f} steps/s={throughput:.0f}'
            ).format(
                steps=self.num_timesteps,
                games=games,
                wins=self.outcomes['win'],
                losses=self.outcomes['loss'],
                draws=self.outcomes['draw'],
                truncated=self.outcomes['truncated'],
                white_games=self.color_games['white'],
                black_games=self.color_games['black'],
                win_rate=self.outcomes['win'] / games,
                legal_rate=self.legal_actions / self.attempts,
                moves=self.agent_moves / games,
                throughput=self.num_timesteps / elapsed,
            ),
            flush=True,
        )

    def _on_rollout_start(self) -> None:
        now = time.monotonic()
        if self._waiting_for_update and self._phase_started_at is not None:
            self.update_seconds += now - self._phase_started_at
        self._phase_started_at = now
        self._waiting_for_update = False

    def _on_rollout_end(self) -> None:
        now = time.monotonic()
        if self._phase_started_at is not None:
            self.rollout_seconds += now - self._phase_started_at
        self._phase_started_at = now
        self._waiting_for_update = True

    def _on_training_end(self) -> None:
        if self._waiting_for_update and self._phase_started_at is not None:
            self.update_seconds += time.monotonic() - self._phase_started_at
            self._waiting_for_update = False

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
            'mean_longest_legal_streak': (
                self.total_longest_legal_streaks / games if games else 0.0
            ),
            'longest_legal_streak': self.longest_legal_streak,
            'win_rate': self.outcomes['win'] / games if games else 0.0,
            'loss_rate': self.outcomes['loss'] / games if games else 0.0,
            'draw_rate': self.outcomes['draw'] / games if games else 0.0,
            'truncation_rate': (
                self.outcomes['truncated'] / games if games else 0.0
            ),
            'rollout_seconds': self.rollout_seconds,
            'update_seconds': self.update_seconds,
            'episodes': self.outcomes,
            'games_by_agent_color': self.color_games,
            'outcomes_by_agent_color': self.color_outcomes,
        }


def create_training_environment(
    mask_legal_moves: bool,
    max_steps: int,
    reward_mode: str,
    legal_move_reward: float,
    streak_reward: float,
    action_mode: str,
    promotion_mode: str,
    starting_preset: str,
    replay_preset: Optional[str],
    replay_probability: float,
    opponent_policy: str,
    opponent_model_path: Optional[str],
    opponent_deterministic: bool,
    stockfish_path: Optional[str],
    stockfish_skill_level: int,
    stockfish_time_ms: int,
    stockfish_depth: int,
    stockfish_nodes: int,
    stockfish_threads: int,
    stockfish_hash_mb: int,
    agent_color: str,
) -> Monitor:
    return Monitor(
        ChessLearningEnv(
            mask_legal_moves=mask_legal_moves,
            max_steps=max_steps,
            reward_mode=reward_mode,
            legal_move_reward=legal_move_reward,
            streak_reward=streak_reward,
            action_mode=action_mode,
            promotion_mode=promotion_mode,
            starting_preset=starting_preset,
            replay_preset=replay_preset,
            replay_probability=replay_probability,
            opponent_policy=opponent_policy,
            opponent_model_path=opponent_model_path,
            opponent_deterministic=opponent_deterministic,
            stockfish_path=stockfish_path,
            stockfish_skill_level=stockfish_skill_level,
            stockfish_time_ms=stockfish_time_ms,
            stockfish_depth=stockfish_depth,
            stockfish_nodes=stockfish_nodes,
            stockfish_threads=stockfish_threads,
            stockfish_hash_mb=stockfish_hash_mb,
            agent_color=agent_color,
        )
    )


def create_vector_environment(
    num_envs: int,
    mask_legal_moves: bool,
    max_steps: int,
    reward_mode: str,
    legal_move_reward: float,
    streak_reward: float,
    action_mode: str,
    promotion_mode: str,
    starting_preset: str,
    replay_preset: Optional[str],
    replay_probability: float,
    opponent_policy: str,
    opponent_model_path: Optional[str],
    opponent_deterministic: bool,
    stockfish_path: Optional[str],
    stockfish_skill_level: int,
    stockfish_time_ms: int,
    stockfish_depth: int,
    stockfish_nodes: int,
    stockfish_threads: int,
    stockfish_hash_mb: int,
    agent_color: str,
) -> Union[DummyVecEnv, SubprocVecEnv]:
    if num_envs < 1:
        raise ValueError('num_envs must be at least 1')

    factory = partial(
        create_training_environment,
        mask_legal_moves,
        max_steps,
        reward_mode,
        legal_move_reward,
        streak_reward,
        action_mode,
        promotion_mode,
        starting_preset,
        replay_preset,
        replay_probability,
        opponent_policy,
        opponent_model_path,
        opponent_deterministic,
        stockfish_path,
        stockfish_skill_level,
        stockfish_time_ms,
        stockfish_depth,
        stockfish_nodes,
        stockfish_threads,
        stockfish_hash_mb,
        agent_color,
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
    legal_move_reward: float = 0.0,
    streak_reward: float = 0.0,
    action_mode: str = 'full',
    promotion_mode: str = 'all',
    starting_preset: str = 'full',
    opponent_policy: str = 'random',
    opponent_model_path: Optional[str] = None,
    opponent_deterministic: bool = True,
    stockfish_path: Optional[str] = None,
    stockfish_skill_level: int = 5,
    stockfish_time_ms: int = 25,
    stockfish_depth: int = 0,
    stockfish_nodes: int = 0,
    stockfish_threads: int = 1,
    stockfish_hash_mb: int = 64,
    agent_color: str = 'white',
) -> Dict[str, Any]:
    env = ChessLearningEnv(
        mask_legal_moves=mode == 'masked',
        max_steps=max_steps,
        reward_mode=reward_mode,
        legal_move_reward=legal_move_reward,
        streak_reward=streak_reward,
        action_mode=action_mode,
        promotion_mode=promotion_mode,
        starting_preset=starting_preset,
        opponent_policy=opponent_policy,
        opponent_model_path=opponent_model_path,
        opponent_deterministic=opponent_deterministic,
        stockfish_path=stockfish_path,
        stockfish_skill_level=stockfish_skill_level,
        stockfish_time_ms=stockfish_time_ms,
        stockfish_depth=stockfish_depth,
        stockfish_nodes=stockfish_nodes,
        stockfish_threads=stockfish_threads,
        stockfish_hash_mb=stockfish_hash_mb,
        agent_color=agent_color,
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
    longest_streak_total = 0
    longest_streak = 0
    color_games = {'white': 0, 'black': 0}
    color_outcomes = {
        color: {
            'win': 0,
            'loss': 0,
            'draw': 0,
            'truncated': 0,
        }
        for color in ('white', 'black')
    }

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
        agent_color = info['agent_color']
        color_games[agent_color] += 1
        color_outcomes[agent_color][info['episode_outcome']] += 1
        streak = info['longest_legal_streak']
        longest_streak_total += streak
        longest_streak = max(longest_streak, streak)

    result = {
        'episodes': outcomes,
        'attempts': attempts,
        'legal_actions': legal_actions,
        'illegal_actions': attempts - legal_actions,
        'legal_action_rate': (
            legal_actions / attempts if attempts else 0.0
        ),
        'mean_reward': reward_total / episodes if episodes else 0.0,
        'mean_longest_legal_streak': (
            longest_streak_total / episodes if episodes else 0.0
        ),
        'longest_legal_streak': longest_streak,
        'games_by_agent_color': color_games,
        'outcomes_by_agent_color': color_outcomes,
    }
    env.close()
    return result


def evaluate_suite(
    model: Any,
    mode: str,
    seed: int,
    episodes: int,
    max_steps: int,
    reward_mode: str,
    legal_move_reward: float,
    streak_reward: float,
    action_mode: str,
    promotion_mode: str,
    starting_preset: str,
    opponent_policy: str,
    opponent_model_path: Optional[str],
    opponent_deterministic: bool,
    stockfish_path: Optional[str],
    stockfish_skill_level: int,
    stockfish_time_ms: int,
    stockfish_depth: int,
    stockfish_nodes: int,
    stockfish_threads: int,
    stockfish_hash_mb: int,
    agent_color: str,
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
            legal_move_reward=legal_move_reward,
            streak_reward=streak_reward,
            action_mode=action_mode,
            promotion_mode=promotion_mode,
            starting_preset=starting_preset,
            opponent_policy=opponent_policy,
            opponent_model_path=opponent_model_path,
            opponent_deterministic=opponent_deterministic,
            stockfish_path=stockfish_path,
            stockfish_skill_level=stockfish_skill_level,
            stockfish_time_ms=stockfish_time_ms,
            stockfish_depth=stockfish_depth,
            stockfish_nodes=stockfish_nodes,
            stockfish_threads=stockfish_threads,
            stockfish_hash_mb=stockfish_hash_mb,
            agent_color=agent_color,
        ),
        'stochastic': evaluate(
            model,
            mode,
            seed,
            episodes,
            max_steps,
            reward_mode,
            deterministic=False,
            legal_move_reward=legal_move_reward,
            streak_reward=streak_reward,
            action_mode=action_mode,
            promotion_mode=promotion_mode,
            starting_preset=starting_preset,
            opponent_policy=opponent_policy,
            opponent_model_path=opponent_model_path,
            opponent_deterministic=opponent_deterministic,
            stockfish_path=stockfish_path,
            stockfish_skill_level=stockfish_skill_level,
            stockfish_time_ms=stockfish_time_ms,
            stockfish_depth=stockfish_depth,
            stockfish_nodes=stockfish_nodes,
            stockfish_threads=stockfish_threads,
            stockfish_hash_mb=stockfish_hash_mb,
            agent_color=agent_color,
        ),
        'random_legal': evaluate(
            model,
            mode,
            seed,
            episodes,
            max_steps,
            reward_mode,
            random_legal=True,
            legal_move_reward=legal_move_reward,
            streak_reward=streak_reward,
            action_mode=action_mode,
            promotion_mode=promotion_mode,
            starting_preset=starting_preset,
            opponent_policy=opponent_policy,
            opponent_model_path=opponent_model_path,
            opponent_deterministic=opponent_deterministic,
            stockfish_path=stockfish_path,
            stockfish_skill_level=stockfish_skill_level,
            stockfish_time_ms=stockfish_time_ms,
            stockfish_depth=stockfish_depth,
            stockfish_nodes=stockfish_nodes,
            stockfish_threads=stockfish_threads,
            stockfish_hash_mb=stockfish_hash_mb,
            agent_color=agent_color,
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
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--n-epochs', type=int, default=4)
    parser.add_argument(
        '--policy-architecture',
        choices=('small-mlp', 'large-mlp', 'board-cnn'),
        default='small-mlp',
        help='Policy architecture; changing it requires a fresh model',
    )
    parser.add_argument(
        '--num-envs',
        type=int,
        default=min(16, os.cpu_count() or 1),
        help='Number of chess environments collecting rollouts in parallel',
    )
    parser.add_argument(
        '--torch-threads',
        type=int,
        default=min(8, os.cpu_count() or 1),
        help='CPU threads used by PyTorch for policy optimization',
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-episode-steps', type=int, default=200)
    parser.add_argument(
        '--starting-preset',
        choices=('full', 'opening', 'middlegame', 'endgame'),
        default='full',
        help='Initial-position curriculum preset',
    )
    parser.add_argument(
        '--legal-move-reward',
        type=float,
        default=0.0,
        help='Additional reward for each legal agent move',
    )
    parser.add_argument(
        '--replay-preset',
        choices=('opening', 'middlegame', 'endgame'),
        help='Earlier position preset retained in each new curriculum stage',
    )
    parser.add_argument(
        '--streak-reward',
        type=float,
        default=0.0,
        help='Per-step increasing bonus for consecutive legal moves',
    )
    parser.add_argument(
        '--action-mode',
        choices=('full', 'from-to'),
        default='full',
        help=(
            'Action head: full 20,480 actions or '
            'queen-promoted 4,096 actions'
        ),
    )
    parser.add_argument(
        '--replay-probability',
        type=float,
        default=0.0,
        help='Fraction of training episodes drawn from --replay-preset',
    )
    parser.add_argument(
        '--promotion-mode',
        choices=('all', 'queen-only', 'none'),
        default='all',
        help='Promotion complexity allowed in the curriculum stage',
    )
    parser.add_argument(
        '--opponent-policy',
        choices=('random', 'self', 'stockfish'),
        default='random',
        help='Random, frozen self-play, or Stockfish opponent',
    )
    parser.add_argument(
        '--agent-color',
        choices=('white', 'black', 'alternating'),
        default='white',
        help='Side learned in each episode',
    )
    parser.add_argument(
        '--opponent-model',
        type=Path,
        help='Frozen self-play checkpoint; defaults to the resumed model',
    )
    parser.add_argument(
        '--opponent-stochastic',
        action='store_true',
        help='Sample actions from the frozen self-play opponent',
    )
    parser.add_argument('--stockfish-path', type=Path)
    parser.add_argument('--stockfish-skill-level', type=int, default=5)
    parser.add_argument('--stockfish-time-ms', type=int, default=25)
    parser.add_argument('--stockfish-depth', type=int, default=0)
    parser.add_argument('--stockfish-nodes', type=int, default=0)
    parser.add_argument('--stockfish-threads', type=int, default=1)
    parser.add_argument('--stockfish-hash-mb', type=int, default=64)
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


def configure_training_updates(model: Any, args: argparse.Namespace) -> None:
    if args.batch_size < 2:
        raise ValueError('batch_size must be at least 2')
    if args.n_epochs < 1:
        raise ValueError('n_epochs must be positive')
    if args.n_steps < 1:
        raise ValueError('n_steps must be positive')

    buffer_size = model.env.num_envs * args.n_steps
    if buffer_size < args.batch_size:
        raise ValueError(
            'batch_size ({}) must not exceed rollout buffer size ({})'
            .format(args.batch_size, buffer_size)
        )
    if buffer_size % args.batch_size != 0:
        raise ValueError(
            'batch_size ({}) must divide rollout buffer size ({})'
            .format(args.batch_size, buffer_size)
        )

    needs_new_buffer = (
        model.n_steps != args.n_steps
        or model.n_envs != model.env.num_envs
    )
    model.n_steps = args.n_steps
    model.batch_size = args.batch_size
    model.n_epochs = args.n_epochs
    if needs_new_buffer:
        model.rollout_buffer = model.rollout_buffer_class(
            args.n_steps,
            model.observation_space,
            model.action_space,
            model.device,
            gamma=model.gamma,
            gae_lambda=model.gae_lambda,
            n_envs=model.env.num_envs,
            **model.rollout_buffer_kwargs,
        )
        model.n_envs = model.env.num_envs


def loaded_policy_architecture(model: Any) -> str:
    if isinstance(model.policy.features_extractor, ChessBoardExtractor):
        return 'board-cnn'
    net_arch = model.policy_kwargs.get('net_arch', [64, 64])
    if net_arch == [256, 256, 256]:
        return 'large-mlp'
    return 'small-mlp'


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.eval_only and not args.resume:
        raise ValueError('--eval-only requires --resume')
    if args.torch_threads < 1:
        raise ValueError('torch_threads must be at least 1')
    if args.opponent_policy == 'self' and args.mode != 'masked':
        raise ValueError(
            'self-play is currently supported only in masked mode'
        )
    if args.opponent_policy == 'stockfish':
        if args.stockfish_path is None:
            raise ValueError('--stockfish-path is required for Stockfish')
        if not args.stockfish_path.exists():
            raise FileNotFoundError(
                'Stockfish executable not found: {}'.format(
                    args.stockfish_path
                )
            )
    elif args.stockfish_path is not None:
        raise ValueError(
            '--stockfish-path requires --opponent-policy stockfish; '
            'current opponent is {}'.format(args.opponent_policy)
        )
    if (
        args.opponent_policy != 'stockfish'
        and (
            args.stockfish_skill_level != 5
            or args.stockfish_time_ms != 25
            or args.stockfish_depth != 0
            or args.stockfish_nodes != 0
            or args.stockfish_threads != 1
            or args.stockfish_hash_mb != 64
        )
    ):
        raise ValueError(
            'Stockfish search options require --opponent-policy stockfish'
        )
    torch.set_num_threads(args.torch_threads)
    resumed_model = None
    if args.resume:
        resumed_model = resolve_model_path(
            args.resume,
            args.output_root,
            args.mode,
        )
    opponent_model = args.opponent_model
    if args.opponent_policy == 'self' and opponent_model is None:
        if resumed_model is None:
            raise ValueError(
                'self-play requires --resume or --opponent-model'
            )
        opponent_model = resumed_model
    elif opponent_model is not None:
        opponent_model = resolve_model_path(
            opponent_model,
            args.output_root,
            args.mode,
        )

    effective_num_envs = 1 if args.eval_only else args.num_envs
    environment = create_vector_environment(
        num_envs=effective_num_envs,
        mask_legal_moves=args.mode == 'masked',
        max_steps=args.max_episode_steps,
        reward_mode=args.reward_mode,
        legal_move_reward=args.legal_move_reward,
        streak_reward=args.streak_reward,
        action_mode=args.action_mode,
        promotion_mode=args.promotion_mode,
        starting_preset=args.starting_preset,
        replay_preset=args.replay_preset,
        replay_probability=args.replay_probability,
        opponent_policy=args.opponent_policy,
        opponent_model_path=(
            str(opponent_model) if opponent_model is not None else None
        ),
        opponent_deterministic=not args.opponent_stochastic,
        stockfish_path=(
            str(args.stockfish_path) if args.stockfish_path else None
        ),
        stockfish_skill_level=args.stockfish_skill_level,
        stockfish_time_ms=args.stockfish_time_ms,
        stockfish_depth=args.stockfish_depth,
        stockfish_nodes=args.stockfish_nodes,
        stockfish_threads=args.stockfish_threads,
        stockfish_hash_mb=args.stockfish_hash_mb,
        agent_color=args.agent_color,
    )
    algorithm = MaskablePPO if args.mode == 'masked' else PPO
    resumed_from: Optional[Union[str, Path]] = None
    if args.resume:
        assert resumed_model is not None
        model = algorithm.load(resumed_model, env=None, device=args.device)
        actual_architecture = loaded_policy_architecture(model)
        if args.policy_architecture != actual_architecture:
            environment.close()
            raise ValueError(
                'checkpoint architecture is {}; pass '
                '--policy-architecture {} when resuming'.format(
                    actual_architecture,
                    actual_architecture,
                )
            )
        expected_actions = environment.action_space.n
        if model.action_space.n != expected_actions:
            environment.close()
            raise ValueError(
                'model has {} actions but --action-mode {} needs {}; '
                'use a fresh output root or matching action mode'.format(
                    model.action_space.n,
                    args.action_mode,
                    expected_actions,
                )
            )
        model.set_env(environment)
        resumed_from = resumed_model
    else:
        model = algorithm(
            'MlpPolicy',
            environment,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            policy_kwargs=policy_kwargs(args.policy_architecture),
            verbose=1,
        )

    if not args.eval_only:
        configure_training_updates(model, args)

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
        legal_move_reward=args.legal_move_reward,
        streak_reward=args.streak_reward,
        action_mode=args.action_mode,
        promotion_mode=args.promotion_mode,
        starting_preset=args.starting_preset,
        opponent_policy=args.opponent_policy,
        opponent_model_path=(
            str(opponent_model) if opponent_model is not None else None
        ),
        opponent_deterministic=not args.opponent_stochastic,
        stockfish_path=(
            str(args.stockfish_path) if args.stockfish_path else None
        ),
        stockfish_skill_level=args.stockfish_skill_level,
        stockfish_time_ms=args.stockfish_time_ms,
        stockfish_depth=args.stockfish_depth,
        stockfish_nodes=args.stockfish_nodes,
        stockfish_threads=args.stockfish_threads,
        stockfish_hash_mb=args.stockfish_hash_mb,
        agent_color=args.agent_color,
    )
    summary = {
        'algorithm': algorithm.__name__,
        'mode': args.mode,
        'reward_mode': args.reward_mode,
        'starting_preset': args.starting_preset,
        'legal_move_reward': args.legal_move_reward,
        'streak_reward': args.streak_reward,
        'action_mode': args.action_mode,
        'promotion_mode': args.promotion_mode,
        'opponent_policy': args.opponent_policy,
        'opponent_effective': (
            'stockfish skill={} time_ms={} depth={} nodes={}'.format(
                args.stockfish_skill_level,
                args.stockfish_time_ms,
                args.stockfish_depth,
                args.stockfish_nodes,
            )
            if args.opponent_policy == 'stockfish'
            else args.opponent_policy
        ),
        'opponent_model': str(opponent_model) if opponent_model else None,
        'opponent_deterministic': not args.opponent_stochastic,
        'stockfish_path': (
            str(args.stockfish_path) if args.stockfish_path else None
        ),
        'stockfish_skill_level': args.stockfish_skill_level,
        'stockfish_time_ms': args.stockfish_time_ms,
        'stockfish_depth': args.stockfish_depth,
        'stockfish_nodes': args.stockfish_nodes,
        'stockfish_threads': args.stockfish_threads,
        'stockfish_hash_mb': args.stockfish_hash_mb,
        'agent_color': args.agent_color,
        'timesteps': 0 if args.eval_only else args.timesteps,
        'num_envs': effective_num_envs,
        'rollout_steps_per_update': (
            0 if args.eval_only else args.n_steps * effective_num_envs
        ),
        'batch_size': args.batch_size,
        'n_epochs': args.n_epochs,
        'policy_architecture': args.policy_architecture,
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
