import chess.pgn
import numpy as np
from state_representation import board_to_tensor
from action_encoding import encode_move

def load_games(pgn_path, max_games = 100):
    games = []

    with open(pgn_path) as pgn:
        for i in range(max_games):
            game = chess.pgn.read_game(pgn)
            if game is None:
                break
            games.append(game)
    return games

def extract_training_data_from_games(games):
    """
    going to convert games ino tuples for the buffer
    """
    data = []
    for game in games:
        board = game.board()
        
        for move in game.mainline_moves():
            state = board_to_tensor(board)
            action = encode_move(move)
            board.push(move)
            next_state = board_to_tensor(board)
            next_fen = board.fen()
            done = board.is_game_over()
            reward = 0.0
            data.append((state, action, reward, next_state, done, next_fen))
            if done:
                break
    return data