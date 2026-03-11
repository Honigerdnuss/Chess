import random
import chess
from bots import Bot
from alpha_beta import choose_best_move_ab, INFINITY


class MonteCarloAlphaBetaBot(Bot):
    def __init__(self, name="MonteCarloAlphaBetaBot", depth=2, num_simulations=20, max_rollout_moves=100, seed=None):
        super().__init__(name)
        self.depth = depth
        self.num_simulations = num_simulations
        self.max_rollout_moves = max_rollout_moves
        self.rng = random.Random(seed)

    def evaluate_board(self, board):
        if board.is_checkmate():
            return -INFINITY

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.can_claim_threefold_repetition()
        ):
            return 0

        total_score = 0

        for _ in range(self.num_simulations):
            total_score += self._playout(board.copy())

        average_score = total_score / self.num_simulations
        return int(average_score * 1000)

    def _playout(self, board):
        start_turn = board.turn

        for _ in range(self.max_rollout_moves):
            if board.is_game_over(claim_draw=True):
                break

            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break

            move = self.rng.choice(legal_moves)
            board.push(move)

        if board.is_checkmate():
            winner = not board.turn
            return 1.0 if winner == start_turn else -1.0

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.can_claim_threefold_repetition()
        ):
            return 0.0

        return 0.0

    def select_move(self, board):
        return choose_best_move_ab(board, self.depth, self.evaluate_board)