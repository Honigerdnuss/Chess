import random
import chess
from bots import Bot
from imitation_learning import ImitationBot

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

class MonteCarloBot(Bot):
    def __init__(
        self,
        model_path,
        name="MonteCarloBot",
        simulations_per_move=5,
        max_rollout_moves=100,
        top_n_moves=None,
        seed=None,
    ):
        super().__init__(name)

        self.simulations_per_move = simulations_per_move
        self.max_rollout_moves = max_rollout_moves
        self.top_n_moves = top_n_moves
        self.rng = random.Random(seed)
        self.rollout_policy = ImitationBot(
            model_path=model_path,
            name="RolloutImitationBot",
        )

    def select_move(self, board):
        legal_moves = self._candidate_moves(board)
        if not legal_moves:
            raise ValueError("No legal moves available.")

        root_turn = board.turn
        best_move = None
        best_score = float("-inf")

        for move in legal_moves:
            score = self._estimate_move(board, move, root_turn)

            if score > best_score:
                best_score = score
                best_move = move

        return best_move

    def _candidate_moves(self, board):
        legal_moves = list(board.legal_moves)

        if self.top_n_moves is None or self.top_n_moves >= len(legal_moves):
            return legal_moves

        return self.rollout_policy.top_moves(board, self.top_n_moves)

    def _estimate_move(self, board, move, root_turn):
        total_score = 0.0

        for _ in range(self.simulations_per_move):
            rollout_board = board.copy(stack=False)
            rollout_board.push(move)
            total_score += self._playout(rollout_board, root_turn)

        return total_score / self.simulations_per_move

    def _playout(self, board, root_turn):
        for _ in range(self.max_rollout_moves):
            if board.is_game_over(claim_draw=True):
                return self._terminal_score(board, root_turn)

            move = self.rollout_policy.sample_move(board, rng=self.rng)
            board.push(move)

        if board.is_game_over(claim_draw=True):
            return self._terminal_score(board, root_turn)

        return self._material_score(board, root_turn)

    def _terminal_score(self, board, root_turn):
        if board.is_checkmate():
            winner = not board.turn
            return 1.0 if winner == root_turn else -1.0

        return 0.0

    def _material_score(self, board, root_turn):
        white_material = 0
        black_material = 0

        for piece_type, value in PIECE_VALUES.items():
            white_material += len(board.pieces(piece_type, chess.WHITE)) * value
            black_material += len(board.pieces(piece_type, chess.BLACK)) * value

        score = white_material - black_material
        normalized = max(-1.0, min(1.0, score / 39.0))

        return normalized if root_turn == chess.WHITE else -normalized