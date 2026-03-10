import chess
from bots import Bot
from alpha_beta import choose_best_move_ab, INFINITY

piece_values = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0
}


class SimpleAlphaBetaBot(Bot):
    def __init__(self, name="AlphaBetaBot", depth=2):
        super().__init__(name)
        self.depth = depth

    def evaluate_board(self, board) -> int:
        if board.is_checkmate():
            return -INFINITY

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.can_claim_threefold_repetition()
        ):
            return 0

        score = 0
        for piece_type, val in piece_values.items():
            score += val * (
                len(board.pieces(piece_type, chess.WHITE))
                - len(board.pieces(piece_type, chess.BLACK))
            )

        return score if board.turn == chess.WHITE else -score

    def select_move(self, board: chess.Board) -> chess.Move:
        return choose_best_move_ab(board, self.depth, self.evaluate_board)