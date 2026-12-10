from typing import Any, Dict, Optional, Tuple

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces


PROMOTIONS = (
    None,
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT,
)
PROMOTION_TO_INDEX = {
    promotion: index for index, promotion in enumerate(PROMOTIONS)
}
ACTION_COUNT = 64 * 64 * len(PROMOTIONS)
FROM_TO_ACTION_COUNT = 64 * 64

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

CURRICULUM_FENS = {
    'opening': (
        chess.STARTING_FEN,
        'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 2 2',
        'rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2',
    ),
    'middlegame': (
        'r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/'
        'R1BQ1RK1 w - - 6 7',
        'r2q1rk1/ppp1bppp/2npbn2/4p3/2P1P3/2N2N2/PP1Q1PPP/'
        '2KR1B1R w - - 8 9',
    ),
    'endgame': (
        '8/8/8/3k4/8/3K4/5P2/8 w - - 0 1',
        '8/8/5k2/8/3P4/8/5K2/6R1 w - - 0 1',
        '8/6pp/5k2/8/4P3/5K2/6PP/8 w - - 0 1',
    ),
}


def move_to_action(move: chess.Move, action_mode: str = 'full') -> int:
    """Encode a python-chess move in the environment's fixed action space."""
    if action_mode == 'from-to':
        return move.from_square * 64 + move.to_square
    if action_mode != 'full':
        raise ValueError('unknown action_mode: ' + action_mode)
    promotion_index = PROMOTION_TO_INDEX[move.promotion]
    return (
        (move.from_square * 64 + move.to_square) * len(PROMOTIONS)
        + promotion_index
    )


def action_to_move(action: int, action_mode: str = 'full') -> chess.Move:
    """Decode an environment action into a python-chess move."""
    action_count = (
        FROM_TO_ACTION_COUNT if action_mode == 'from-to' else ACTION_COUNT
    )
    if action_mode not in ('full', 'from-to'):
        raise ValueError('unknown action_mode: ' + action_mode)
    if not 0 <= action < action_count:
        raise ValueError(
            'action must be between 0 and {}'.format(action_count - 1)
        )

    if action_mode == 'from-to':
        from_square, to_square = divmod(action, 64)
        return chess.Move(from_square, to_square)

    move_index, promotion_index = divmod(action, len(PROMOTIONS))
    from_square, to_square = divmod(move_index, 64)
    return chess.Move(
        from_square,
        to_square,
        promotion=PROMOTIONS[promotion_index],
    )


class ChessLearningEnv(gym.Env):
    """A one-agent chess environment with a random legal opponent."""

    metadata = {'render_modes': ['ansi']}

    def __init__(
        self,
        mask_legal_moves: bool = True,
        max_steps: int = 200,
        reward_mode: str = 'outcome',
        illegal_move_penalty: float = -0.1,
        legal_move_reward: float = 0.0,
        streak_reward: float = 0.0,
        action_mode: str = 'full',
        promotion_mode: str = 'all',
        starting_fen: Optional[str] = None,
        starting_preset: str = 'full',
        replay_preset: Optional[str] = None,
        replay_probability: float = 0.0,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        if max_steps <= 0:
            raise ValueError('max_steps must be positive')
        if reward_mode not in ('outcome', 'material'):
            raise ValueError('reward_mode must be outcome or material')
        if starting_preset not in ('full',) + tuple(CURRICULUM_FENS):
            raise ValueError('unknown starting_preset: ' + starting_preset)
        if replay_preset is not None and replay_preset not in CURRICULUM_FENS:
            raise ValueError('unknown replay_preset: ' + replay_preset)
        if not 0.0 <= replay_probability <= 1.0:
            raise ValueError('replay_probability must be between 0 and 1')
        if promotion_mode not in ('all', 'queen-only', 'none'):
            raise ValueError('unknown promotion_mode: ' + promotion_mode)
        if action_mode not in ('full', 'from-to'):
            raise ValueError('unknown action_mode: ' + action_mode)

        self.mask_legal_moves = mask_legal_moves
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.illegal_move_penalty = illegal_move_penalty
        self.legal_move_reward = legal_move_reward
        self.streak_reward = streak_reward
        self.action_mode = action_mode
        self.promotion_mode = promotion_mode
        self.starting_fen = starting_fen
        self.starting_preset = starting_preset
        self.replay_preset = replay_preset
        self.replay_probability = replay_probability
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(self.action_count)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(8, 8, 19),
            dtype=np.float32,
        )
        self.board = chess.Board()
        self.steps = 0
        self.agent_moves = 0
        self.illegal_actions = 0
        self.current_legal_streak = 0
        self.longest_legal_streak = 0
        self._previous_material = 0
        self._action_mask = np.zeros(self.action_count, dtype=np.bool_)

    @property
    def action_count(self) -> int:
        if self.action_mode == 'from-to':
            return FROM_TO_ACTION_COUNT
        return ACTION_COUNT

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        fen = options.get('fen', self.starting_fen)
        preset = self.starting_preset
        if (
            fen is None
            and self.replay_preset is not None
            and self.np_random.random() < self.replay_probability
        ):
            preset = self.replay_preset
        if fen is None and preset != 'full':
            positions = CURRICULUM_FENS[preset]
            fen = positions[int(self.np_random.integers(len(positions)))]
        self.board = chess.Board(fen=fen) if fen else chess.Board()
        if self.board.turn != chess.WHITE:
            raise ValueError('the learning agent must start as white')
        if self.board.is_game_over():
            raise ValueError('the learning episode cannot start game over')

        self.steps = 0
        self.agent_moves = 0
        self.illegal_actions = 0
        self.current_legal_streak = 0
        self.longest_legal_streak = 0
        self._previous_material = self._material_balance()
        info = {
            'action_masks': self.action_masks(),
            'mask_legal_moves': self.mask_legal_moves,
        }
        return self._observation(), info

    def step(
        self,
        action: int,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.steps += 1
        move = action_to_move(int(action), self.action_mode)
        if self.action_mode == 'from-to':
            piece = self.board.piece_at(move.from_square)
            promotion_rank = 7 if self.board.turn == chess.WHITE else 0
            if (
                piece is not None
                and piece.piece_type == chess.PAWN
                and chess.square_rank(move.to_square) == promotion_rank
            ):
                move = chess.Move(
                    move.from_square,
                    move.to_square,
                    promotion=chess.QUEEN,
                )
        legal = (
            move in self.board.legal_moves
            and self._promotion_allowed(move)
        )
        reward = 0.0
        terminated = False
        truncated = False

        if not legal:
            self.illegal_actions += 1
            self.current_legal_streak = 0
            if self.mask_legal_moves:
                raise RuntimeError(
                    'a masked policy attempted an illegal chess move'
                )
            reward = self.illegal_move_penalty
            truncated = self.steps >= self.max_steps
        else:
            self.board.push(move)
            self.agent_moves += 1
            self.current_legal_streak += 1
            self.longest_legal_streak = max(
                self.longest_legal_streak,
                self.current_legal_streak,
            )

            if self.board.is_game_over():
                terminated = True
            else:
                self._push_random_opponent_move()
                terminated = self.board.is_game_over()

            reward = (
                self._step_reward(terminated)
                + self.legal_move_reward
                + self.streak_reward
                * (self.current_legal_streak - 1)
            )
            truncated = not terminated and self.steps >= self.max_steps

        info = self._step_info(legal, terminated, truncated)
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            info,
        )

    def action_masks(self) -> np.ndarray:
        self._action_mask.fill(False)
        for move in self.board.legal_moves:
            if self._promotion_allowed(move):
                self._action_mask[
                    move_to_action(move, self.action_mode)
                ] = True
        return self._action_mask

    def _promotion_allowed(self, move: chess.Move) -> bool:
        if self.action_mode == 'from-to':
            return move.promotion is None or move.promotion == chess.QUEEN
        if move.promotion is None or self.promotion_mode == 'all':
            return True
        if self.promotion_mode == 'queen-only':
            return move.promotion == chess.QUEEN
        return False

    def render(self) -> Optional[str]:
        position = str(self.board)
        if self.render_mode == 'ansi':
            return position
        return None

    def _observation(self) -> np.ndarray:
        observation = np.zeros((8, 8, 19), dtype=np.float32)
        for square, piece in self.board.piece_map().items():
            rank = chess.square_rank(square)
            file_index = chess.square_file(square)
            row = 7 - rank
            color_offset = 0 if piece.color == chess.WHITE else 6
            channel = piece.piece_type - 1 + color_offset
            observation[row, file_index, channel] = 1.0

        observation[:, :, 12] = float(self.board.turn == chess.WHITE)
        castling_rights = (
            self.board.has_kingside_castling_rights(chess.WHITE),
            self.board.has_queenside_castling_rights(chess.WHITE),
            self.board.has_kingside_castling_rights(chess.BLACK),
            self.board.has_queenside_castling_rights(chess.BLACK),
        )
        for channel, has_right in enumerate(castling_rights, start=13):
            observation[:, :, channel] = float(has_right)

        if self.board.ep_square is not None:
            ep_file = chess.square_file(self.board.ep_square)
            ep_rank = chess.square_rank(self.board.ep_square)
            observation[7 - ep_rank, ep_file, 17] = 1.0

        observation[:, :, 18] = min(self.board.halfmove_clock / 100.0, 1.0)
        return observation

    def _push_random_opponent_move(self) -> None:
        opponent_moves = list(self.board.legal_moves)
        move_index = int(self.np_random.integers(len(opponent_moves)))
        self.board.push(opponent_moves[move_index])

    def _material_balance(self) -> int:
        balance = 0
        for piece_type, value in PIECE_VALUES.items():
            white_count = len(self.board.pieces(piece_type, chess.WHITE))
            black_count = len(self.board.pieces(piece_type, chess.BLACK))
            balance += (white_count - black_count) * value
        return balance

    def _step_reward(self, terminated: bool) -> float:
        reward = self._outcome_reward() if terminated else 0.0
        material = self._material_balance()
        if self.reward_mode == 'material':
            reward += 0.01 * (material - self._previous_material)
        self._previous_material = material
        return reward

    def _outcome_reward(self) -> float:
        outcome = self.board.outcome()
        if outcome is None or outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == chess.WHITE else -1.0

    def _step_info(
        self,
        legal: bool,
        terminated: bool,
        truncated: bool,
    ) -> Dict[str, Any]:
        info = {
            'legal_action': legal,
            'illegal_actions': self.illegal_actions,
            'agent_moves': self.agent_moves,
            'current_legal_streak': self.current_legal_streak,
            'longest_legal_streak': self.longest_legal_streak,
            'ply_count': len(self.board.move_stack),
            'material_balance': self._material_balance(),
        }
        if terminated or truncated:
            outcome = self.board.outcome()
            if truncated:
                info['result'] = 'truncated'
                info['episode_outcome'] = 'truncated'
            elif outcome is None:
                raise RuntimeError('terminated game has no chess outcome')
            elif outcome.winner is None:
                info['result'] = self.board.result()
                info['episode_outcome'] = 'draw'
            elif outcome.winner == chess.WHITE:
                info['result'] = self.board.result()
                info['episode_outcome'] = 'win'
            else:
                info['result'] = self.board.result()
                info['episode_outcome'] = 'loss'
        return info
