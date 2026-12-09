import unittest
import json
from pathlib import Path
import tempfile

import chess

from pychess.learning.chess_env import (
    ACTION_COUNT,
    ChessLearningEnv,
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
