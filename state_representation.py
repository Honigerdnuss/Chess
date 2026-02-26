import numpy as np
import chess

def board_to_tensor(board):
    tensor = np.zeros((12, 8, 8), dtype = np.float32)
    piece_map = board.piece_map()
    for square, piece in piece_map.items():
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)
        piece_type = piece.piece_type
        color = piece.color

        chanell = piece_type - 1
        if not color:
            chanell += 6

        tensor[chanell, row, col] = 1

    return tensor
