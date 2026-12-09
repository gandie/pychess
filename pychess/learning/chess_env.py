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

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def move_to_action(move: chess.Move) -> int:
    """Encode a python-chess move in the environment's fixed action space."""
    promotion_index = PROMOTION_TO_INDEX[move.promotion]
    return (
        (move.from_square * 64 + move.to_square) * len(PROMOTIONS)
        + promotion_index
    )


def action_to_move(action: int) -> chess.Move:
    """Decode an environment action into a python-chess move."""
    if not 0 <= action < ACTION_COUNT:
        raise ValueError(
            'action must be between 0 and {}'.format(ACTION_COUNT - 1)
        )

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
        starting_fen: Optional[str] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        if max_steps <= 0:
            raise ValueError('max_steps must be positive')
        if reward_mode not in ('outcome', 'material'):
            raise ValueError('reward_mode must be outcome or material')

        self.mask_legal_moves = mask_legal_moves
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.illegal_move_penalty = illegal_move_penalty
        self.starting_fen = starting_fen
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(ACTION_COUNT)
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
        self._previous_material = 0

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        fen = options.get('fen', self.starting_fen)
        self.board = chess.Board(fen=fen) if fen else chess.Board()
        if self.board.turn != chess.WHITE:
            raise ValueError('the learning agent must start as white')
        if self.board.is_game_over():
            raise ValueError('the learning episode cannot start game over')

        self.steps = 0
        self.agent_moves = 0
        self.illegal_actions = 0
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
        move = action_to_move(int(action))
        legal = move in self.board.legal_moves
        reward = 0.0
        terminated = False
        truncated = False

        if not legal:
            self.illegal_actions += 1
            if self.mask_legal_moves:
                raise RuntimeError(
                    'a masked policy attempted an illegal chess move'
                )
            reward = self.illegal_move_penalty
            truncated = self.steps >= self.max_steps
        else:
            self.board.push(move)
            self.agent_moves += 1

            if self.board.is_game_over():
                terminated = True
            else:
                self._push_random_opponent_move()
                terminated = self.board.is_game_over()

            reward = self._step_reward(terminated)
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
        mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
        for move in self.board.legal_moves:
            mask[move_to_action(move)] = True
        return mask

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
            'action_masks': self.action_masks(),
            'legal_action': legal,
            'illegal_actions': self.illegal_actions,
            'agent_moves': self.agent_moves,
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
