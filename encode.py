# encode.py
import numpy as np
import chess

# 13 planes:
# 0-5  : White (P,N,B,R,Q,K)
# 6-11 : Black (P,N,B,R,Q,K)
# 12   : Side to move (all 1s if white to move else 0s)
PIECE_TO_PLANE = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}

def board_to_tensor(board: chess.Board) -> np.ndarray:
    x = np.zeros((13, 8, 8), dtype=np.float32)

    for square, piece in board.piece_map().items():
        plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        r = 7 - chess.square_rank(square)   # rank 1 at bottom -> row 7
        c = chess.square_file(square)
        x[plane, r, c] = 1.0

    # side-to-move plane
    x[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    return x