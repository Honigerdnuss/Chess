# encode.py
import chess
import numpy as np

# 18 x 8 x 8:
# 12 piece planes (6 white + 6 black)
# 1 side to move
# 4 castling rights
# 1 en-passant file (encoded as file-hot across columns)
CHANNELS = 18

def board_to_tensor(board: chess.Board) -> np.ndarray:
    x = np.zeros((CHANNELS, 8, 8), dtype=np.float32)

    piece_map = board.piece_map()
    for sq, piece in piece_map.items():
        r = 7 - chess.square_rank(sq)  # row 0 = rank 8
        c = chess.square_file(sq)
        p = piece.piece_type - 1       # 0..5
        offset = 0 if piece.color == chess.WHITE else 6
        x[offset + p, r, c] = 1.0

    # side to move
    if board.turn == chess.WHITE:
        x[12, :, :] = 1.0

    # castling rights
    x[13, :, :] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    x[14, :, :] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    x[15, :, :] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    x[16, :, :] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

    # en-passant file (simple encoding)
    if board.ep_square is not None:
        f = chess.square_file(board.ep_square)
        x[17, :, f] = 1.0

    return x