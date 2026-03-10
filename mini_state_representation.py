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
   tensor = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE) dtype=np.float32)