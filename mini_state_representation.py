import chess 
import numpy as np

BOARD_SIZE = 5
NUM_CHANNELS = 12

def normalize_board(board):
   # keep the agent look at white always
   if board.turn == chess.WHITE:
      return board
   board = board.mirror()
   return board 

def board_to_tensor(board):

    board = normalize_board(board)

    tensor = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    for square, piece in board.piece_map().items():
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        if file >= BOARD_SIZE or rank >= BOARD_SIZE:
            continue
        piece_type = piece.piece_type - 1
        color_offset = 0 if piece.color == chess.WHITE else 6
        channel = piece_type + color_offset
        tensor[channel][rank][file] = 1

    return tensor
