import random
import time
import chess
from tqdm import tqdm


class Bot:
    def __init__(self, name="Bot"):
        self.name = name

    def select_move(self, board):
        raise NotImplementedError("Bots need to implement select_move.")


class RandomBot(Bot):
    def __init__(self, name="RandomBot", seed=None):
        super().__init__(name)
        self.rng = random.Random(seed)

    def select_move(self, board):
        moves = list(board.legal_moves)
        if not moves:
            raise ValueError("No legal moves available.")
        return self.rng.choice(moves)


def play_game(bot_white, bot_black, max_moves=200):
    board = chess.Board()
    white_time = 0.0
    black_time = 0.0

    for _ in tqdm(range(max_moves), desc="Moves in game", leave=False):
        if board.is_game_over(claim_draw=True):
            break

        if board.turn == chess.WHITE:
            start = time.time()
            move = bot_white.select_move(board)
            white_time += time.time() - start
        else:
            start = time.time()
            move = bot_black.select_move(board)
            black_time += time.time() - start

        if move not in board.legal_moves:
            raise ValueError("Illegal move")

        board.push(move)

    return board.result(claim_draw=True), board, white_time, black_time


def play_multiple_games(bot1, bot2, num_games=100):
    results = {
        bot1.name: 0,
        bot2.name: 0,
        "draws": 0,
        f"{bot1.name}-thinking-time-total": 0.0,
        f"{bot2.name}-thinking-time-total": 0.0
    }

    bot1_starts = True
    for _ in tqdm(range(num_games), desc="Games", unit="game"):
        if bot1_starts:
            result, _, white_time, black_time = play_game(bot1, bot2)
            results[f"{bot1.name}-thinking-time-total"] += white_time
            results[f"{bot2.name}-thinking-time-total"] += black_time

            if result == "1-0":
                results[bot1.name] += 1
            elif result == "0-1":
                results[bot2.name] += 1
            else:
                results["draws"] += 1
        else:
            result, _, white_time, black_time = play_game(bot2, bot1)
            results[f"{bot2.name}-thinking-time-total"] += white_time
            results[f"{bot1.name}-thinking-time-total"] += black_time

            if result == "1-0":
                results[bot2.name] += 1
            elif result == "0-1":
                results[bot1.name] += 1
            else:
                results["draws"] += 1

        bot1_starts = not bot1_starts

    return results