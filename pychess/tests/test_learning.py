import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import chess
import gymnasium as gym
import torch

from pychess.learning.chess_env import (
    ACTION_COUNT,
    ChessLearningEnv,
    FROM_TO_ACTION_COUNT,
    action_to_move,
    move_to_action,
)


class TestChessLearningEnv(unittest.TestCase):

    def test_action_encoding_round_trips_legal_moves(self):
        board = chess.Board()
        for move in board.legal_moves:
            self.assertEqual(move, action_to_move(move_to_action(move)))

        promotion = chess.Move(
            chess.A7,
            chess.A8,
            promotion=chess.QUEEN,
        )
        self.assertEqual(
            promotion,
            action_to_move(move_to_action(promotion)),
        )

    def test_from_to_action_space_has_queen_promotion(self):
        env = ChessLearningEnv(
            action_mode='from-to',
            starting_fen='7k/P7/8/8/8/8/8/K7 w - - 0 1',
        )
        env.reset()
        action = move_to_action(
            chess.Move(chess.A7, chess.A8),
            action_mode='from-to',
        )

        _, _, _, _, info = env.step(action)

        self.assertEqual(FROM_TO_ACTION_COUNT, env.action_space.n)
        self.assertTrue(info['legal_action'])
        self.assertEqual(chess.QUEEN, env.board.piece_at(chess.A8).piece_type)

    def test_streak_reward_increases_with_consecutive_legal_moves(self):
        env = ChessLearningEnv(
            mask_legal_moves=False,
            action_mode='from-to',
            legal_move_reward=0.05,
            streak_reward=0.02,
        )
        env.reset(seed=7)
        first = move_to_action(
            chess.Move.from_uci('e2e4'),
            action_mode='from-to',
        )
        _, first_reward, _, _, _ = env.step(first)
        legal_move = next(iter(env.board.legal_moves))
        second = move_to_action(legal_move, action_mode='from-to')
        _, second_reward, _, _, info = env.step(second)

        self.assertAlmostEqual(0.05, first_reward)
        self.assertGreater(second_reward, 0.069)
        self.assertEqual(2, info['current_legal_streak'])

    def test_reset_masks_exactly_the_starting_legal_moves(self):
        env = ChessLearningEnv()
        observation, info = env.reset(seed=7)

        self.assertEqual((8, 8, 19), observation.shape)
        self.assertEqual(ACTION_COUNT, len(info['action_masks']))
        self.assertEqual(20, int(info['action_masks'].sum()))

    def test_legal_action_is_followed_by_random_opponent_move(self):
        env = ChessLearningEnv()
        env.reset(seed=7)
        action = move_to_action(chess.Move.from_uci('e2e4'))

        _, _, terminated, truncated, info = env.step(action)

        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['legal_action'])
        self.assertEqual(1, info['agent_moves'])
        self.assertEqual(2, info['ply_count'])
        self.assertTrue(env.board.turn == chess.WHITE)

    def test_self_play_uses_frozen_opponent_policy(self):
        class LegalOpponent:
            @staticmethod
            def predict(observation, deterministic, action_masks):
                return int(action_masks.argmax()), None

        env = ChessLearningEnv(
            opponent_policy='self',
            opponent_model_path='snapshot.zip',
            action_mode='from-to',
        )
        env._opponent_model = LegalOpponent()
        env.reset(seed=7)

        _, _, _, _, info = env.step(
            move_to_action(
                chess.Move.from_uci('e2e4'),
                action_mode='from-to',
            )
        )

        self.assertEqual(2, info['ply_count'])
        self.assertTrue(env.board.turn == chess.WHITE)
        self.assertTrue(info['legal_action'])

    def test_stockfish_opponent_move_and_cleanup(self):
        class FakeEngine:
            def __init__(self):
                self.quit_called = False

            def play(self, board, limit):
                self.limit = limit
                return SimpleNamespace(
                    move=next(iter(board.legal_moves))
                )

            def quit(self):
                self.quit_called = True

        engine = FakeEngine()
        env = ChessLearningEnv(
            opponent_policy='stockfish',
            stockfish_path='stockfish.exe',
        )
        env._stockfish_engine = engine
        env.reset(seed=7)

        env.step(move_to_action(chess.Move.from_uci('e2e4')))
        env.close()

        self.assertTrue(engine.quit_called)
        self.assertEqual(2, len(env.board.move_stack))

    def test_board_cnn_feature_shape(self):
        from pychess.learning.architecture import ChessBoardExtractor

        space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(8, 8, 19),
            dtype='float32',
        )
        extractor = ChessBoardExtractor(space)
        output = extractor(torch.zeros((2, 8, 8, 19)))

        self.assertEqual((2, 256), tuple(output.shape))

    def test_black_agent_starts_after_opponent_move(self):
        env = ChessLearningEnv(agent_color='black')
        _, info = env.reset(seed=7)

        self.assertEqual('black', info['agent_color'])
        self.assertFalse(env.board.turn)
        self.assertEqual(1, len(env.board.move_stack))

    def test_alternating_color_is_reproducible(self):
        first = ChessLearningEnv(agent_color='alternating')
        second = ChessLearningEnv(agent_color='alternating')

        _, first_info = first.reset(seed=11)
        _, second_info = second.reset(seed=11)

        self.assertEqual(first_info['agent_color'], second_info['agent_color'])
        self.assertEqual(first.board.fen(), second.board.fen())

    def test_black_material_reward_uses_agent_perspective(self):
        env = ChessLearningEnv(
            agent_color='black',
            reward_mode='material',
        )
        env.reset(seed=3)

        self.assertEqual(0, env._material_balance())

    def test_unmasked_illegal_action_does_not_change_position(self):
        env = ChessLearningEnv(
            mask_legal_moves=False,
            illegal_move_penalty=-0.25,
        )
        env.reset(seed=7)
        original_fen = env.board.fen()
        action = move_to_action(chess.Move.from_uci('e2e5'))

        _, reward, terminated, truncated, info = env.step(action)

        self.assertEqual(original_fen, env.board.fen())
        self.assertEqual(-0.25, reward)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info['legal_action'])
        self.assertEqual(1, info['illegal_actions'])

    def test_legal_move_reward_and_streak_are_reported(self):
        env = ChessLearningEnv(
            mask_legal_moves=False,
            legal_move_reward=0.05,
        )
        env.reset(seed=7)

        _, reward, _, _, info = env.step(
            move_to_action(chess.Move.from_uci('e2e4'))
        )

        self.assertGreater(reward, 0.049)
        self.assertEqual(1, info['current_legal_streak'])
        self.assertEqual(1, info['longest_legal_streak'])

        _, _, _, _, info = env.step(
            move_to_action(chess.Move.from_uci('e2e5'))
        )

        self.assertEqual(0, info['current_legal_streak'])
        self.assertEqual(1, info['longest_legal_streak'])

    def test_curriculum_preset_is_reproducible(self):
        first = ChessLearningEnv(starting_preset='opening')
        second = ChessLearningEnv(starting_preset='opening')

        first.reset(seed=19)
        second.reset(seed=19)

        self.assertEqual(first.board.fen(), second.board.fen())
        self.assertTrue(first.board.turn == chess.WHITE)

    def test_replay_preset_can_preserve_prior_curriculum_stage(self):
        env = ChessLearningEnv(
            starting_preset='endgame',
            replay_preset='opening',
            replay_probability=1.0,
        )

        env.reset(seed=19)

        self.assertEqual(
            env.board.piece_map(),
            chess.Board(env.board.fen()).piece_map(),
        )
        self.assertGreater(len(env.board.pieces(chess.PAWN, chess.WHITE)), 0)
        self.assertGreater(len(env.board.pieces(chess.PAWN, chess.WHITE)), 1)

    def test_queen_only_promotion_rule_masks_underpromotions(self):
        env = ChessLearningEnv(
            mask_legal_moves=True,
            promotion_mode='queen-only',
            starting_fen='7k/P7/8/8/8/8/8/K7 w - - 0 1',
        )
        _, info = env.reset()

        queen = move_to_action(
            chess.Move(chess.A7, chess.A8, promotion=chess.QUEEN)
        )
        knight = move_to_action(
            chess.Move(chess.A7, chess.A8, promotion=chess.KNIGHT)
        )
        self.assertTrue(info['action_masks'][queen])
        self.assertFalse(info['action_masks'][knight])

    def test_step_limit_is_reported_as_truncation(self):
        env = ChessLearningEnv(
            mask_legal_moves=False,
            max_steps=1,
        )
        env.reset()

        _, _, terminated, truncated, info = env.step(
            move_to_action(chess.Move.from_uci('e2e5'))
        )

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual('truncated', info['episode_outcome'])

    def test_automatic_75_move_rule_is_reported_as_draw(self):
        env = ChessLearningEnv(
            starting_fen='8/8/8/8/8/7k/8/K6R w - - 149 1',
        )
        env.reset()

        _, reward, terminated, truncated, info = env.step(
            move_to_action(chess.Move.from_uci('a1b1'))
        )

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(0.0, reward)
        self.assertEqual('draw', info['episode_outcome'])

    def test_agent_can_finish_game_with_checkmate(self):
        env = ChessLearningEnv(
            starting_fen='7k/5Q2/6K1/8/8/8/8/8 w - - 0 1',
        )
        env.reset()

        _, reward, terminated, _, info = env.step(
            move_to_action(chess.Move.from_uci('f7g7'))
        )

        self.assertTrue(terminated)
        self.assertEqual(1.0, reward)
        self.assertEqual('win', info['episode_outcome'])

    def test_black_checkmate_is_agent_win(self):
        env = ChessLearningEnv(
            agent_color='black',
            starting_fen='8/8/8/8/8/6k1/5q2/7K b - - 0 1',
        )
        env.reset()

        _, reward, terminated, _, info = env.step(
            move_to_action(chess.Move.from_uci('f2h2'))
        )

        self.assertTrue(terminated)
        self.assertEqual(1.0, reward)
        self.assertEqual('win', info['episode_outcome'])

    def test_random_opponent_is_reproducible(self):
        first = ChessLearningEnv()
        second = ChessLearningEnv()
        action = move_to_action(chess.Move.from_uci('e2e4'))

        first.reset(seed=11)
        second.reset(seed=11)
        first.step(action)
        second.step(action)

        self.assertEqual(first.board.fen(), second.board.fen())

    def test_resume_path_accepts_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_directory = Path(temporary_directory)
            model_path = run_directory / 'model.zip'
            model_path.touch()

            resolved = self._resolve_model_path(run_directory)

            self.assertEqual(model_path, resolved)

    def test_random_legal_evaluation_result_is_json_serializable(self):
        from pychess.learning.train import evaluate

        result = evaluate(
            model=None,
            mode='masked',
            seed=7,
            episodes=1,
            max_steps=1,
            reward_mode='material',
            random_legal=True,
        )

        json.dumps(result)
        self.assertEqual(1, result['attempts'])
        self.assertEqual(1, result['legal_actions'])

    @staticmethod
    def _resolve_model_path(path):
        from pychess.learning.train import resolve_model_path
        return resolve_model_path(path, Path('models'), 'masked')


if __name__ == '__main__':
    unittest.main()
