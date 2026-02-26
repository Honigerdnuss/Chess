import chess
import numpy as np

ACTION_SIZE = 4096

def encode_move(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square

def decode_move(index: int ) -> chess.Move:
    from_square = index // 64
    to_square = index % 64
    return chess.Move(from_square, to_square)

def legal_action_mask(board:chess.Board):
    mask = np.zeros(ACTION_SIZE, dtype=np.float32)
    for move in board.legal_moves:
        idx = encode_move(move)
        mask [idx] = 1.0
    return mask

