import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import chess
import numpy as np
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO

from pychess.learning.chess_env import (
    ACTION_COUNT,
    FROM_TO_ACTION_COUNT,
    action_to_move,
    move_to_action,
)


def resolve_model(model_reference: Path) -> Tuple[Path, Dict[str, Any]]:
    if model_reference.name == 'latest.json':
        latest = json.loads(model_reference.read_text(encoding='utf-8'))
        model_reference = Path(latest['model'])
    elif model_reference.is_dir():
        model_reference = model_reference / 'model.zip'
    elif model_reference.suffix != '.zip' and not model_reference.exists():
        model_reference = model_reference.with_suffix('.zip')

    if not model_reference.exists():
        raise FileNotFoundError('model not found: {}'.format(model_reference))

    config_path = model_reference.parent / 'config.json'
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding='utf-8'))
    else:
        config = {}
    return model_reference, config


def board_observation(board: chess.Board) -> np.ndarray:
    observation = np.zeros((8, 8, 19), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        file_index = chess.square_file(square)
        color_offset = 0 if piece.color == chess.WHITE else 6
        channel = piece.piece_type - 1 + color_offset
        observation[row, file_index, channel] = 1.0

    observation[:, :, 12] = float(board.turn == chess.WHITE)
    castling_rights = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for channel, has_right in enumerate(castling_rights, start=13):
        observation[:, :, channel] = float(has_right)

    if board.ep_square is not None:
        observation[
            7 - chess.square_rank(board.ep_square),
            chess.square_file(board.ep_square),
            17,
        ] = 1.0
    observation[:, :, 18] = min(board.halfmove_clock / 100.0, 1.0)
    return observation


def action_masks(
    board: chess.Board,
    action_mode: str,
    promotion_mode: str,
) -> np.ndarray:
    action_count = (
        FROM_TO_ACTION_COUNT if action_mode == 'from-to' else ACTION_COUNT
    )
    mask = np.zeros(action_count, dtype=np.bool_)
    for move in board.legal_moves:
        if action_mode == 'from-to':
            if move.promotion not in (None, chess.QUEEN):
                continue
        elif promotion_mode == 'queen-only':
            if move.promotion not in (None, chess.QUEEN):
                continue
        elif promotion_mode == 'none' and move.promotion is not None:
            continue
        mask[move_to_action(move, action_mode)] = True
    return mask


def decode_model_action(
    board: chess.Board,
    action: int,
    action_mode: str,
) -> chess.Move:
    move = action_to_move(action, action_mode)
    if action_mode == 'from-to':
        piece = board.piece_at(move.from_square)
        promotion_rank = 7 if board.turn == chess.WHITE else 0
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
    return move


def print_board(board: chess.Board, last_move: str = '') -> None:
    print()
    print(board.unicode())
    turn = 'White' if board.turn == chess.WHITE else 'Black'
    if last_move:
        print('Last move: {}'.format(last_move))
    print('To move: {}'.format(turn))
    print(board.fen())


def human_move(board: chess.Board) -> chess.Move:
    while True:
        text = input('Your move (SAN or UCI, "moves", "quit"): ').strip()
        if text.lower() in ('quit', 'exit', 'q'):
            raise KeyboardInterrupt
        if text.lower() in ('moves', 'legal'):
            print(' '.join(move.uci() for move in board.legal_moves))
            continue
        try:
            move = board.parse_san(text)
        except ValueError:
            try:
                move = chess.Move.from_uci(text)
            except ValueError:
                print('Could not parse that move.')
                continue
        if move not in board.legal_moves:
            print('That move is not legal in this position.')
            continue
        return move


def model_move(
    model: Any,
    board: chess.Board,
    mode: str,
    action_mode: str,
    promotion_mode: str,
    deterministic: bool,
) -> chess.Move:
    masks = action_masks(board, action_mode, promotion_mode)
    observation = board_observation(board)
    if mode == 'masked':
        action, _ = model.predict(
            observation,
            deterministic=deterministic,
            action_masks=masks,
        )
    else:
        action, _ = model.predict(
            observation,
            deterministic=deterministic,
        )
    move = decode_model_action(board, int(action), action_mode)
    if move not in board.legal_moves:
        raise ValueError(
            'model selected illegal move {} ({})'.format(
                move.uci(),
                int(action),
            )
        )
    return move


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Play a console chess game against a saved PPO model.',
    )
    parser.add_argument(
        '--model',
        type=Path,
        required=True,
        help='model.zip, run directory, or latest.json pointer',
    )
    parser.add_argument(
        '--human-side',
        choices=('white', 'black'),
        default='black',
    )
    parser.add_argument(
        '--stochastic',
        action='store_true',
        help='Sample from the model policy instead of choosing its top action',
    )
    parser.add_argument('--fen')
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

    model_path, config = resolve_model(args.model)
    mode = config.get('mode', 'unmasked')
    action_mode = config.get('action_mode', 'full')
    promotion_mode = config.get('promotion_mode', 'all')
    algorithm = MaskablePPO if mode == 'masked' else PPO
    model = algorithm.load(model_path, device='cpu')
    expected_actions = (
        FROM_TO_ACTION_COUNT if action_mode == 'from-to' else ACTION_COUNT
    )
    if model.action_space.n != expected_actions:
        raise ValueError(
            'model config action count does not match saved policy'
        )

    board = chess.Board(args.fen) if args.fen else chess.Board()
    human_color = (
        chess.WHITE if args.human_side == 'white' else chess.BLACK
    )
    print('Loaded {}'.format(model_path))
    print('Model mode: {} / {}'.format(mode, action_mode))
    print_board(board)

    try:
        while not board.is_game_over():
            if board.turn == human_color:
                move = human_move(board)
                label = board.san(move)
            else:
                try:
                    move = model_move(
                        model,
                        board,
                        mode,
                        action_mode,
                        promotion_mode,
                        deterministic=not args.stochastic,
                    )
                except ValueError as error:
                    print('Model error: {}'.format(error))
                    print('Use --stochastic for an unmasked policy.')
                    return 2
                label = '{} ({})'.format(board.san(move), move.uci())
            board.push(move)
            print_board(board, label)
    except KeyboardInterrupt:
        print('\nGame stopped.')
        return 0

    print('Game over: {}'.format(board.result()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
