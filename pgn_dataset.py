import chess
import chess.pgn
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def board_to_tensor(board):
    x = [0.0] * 69

    piece_values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 2.0,
        chess.BISHOP: 3.0,
        chess.ROOK: 4.0,
        chess.QUEEN: 5.0,
        chess.KING: 6.0
    }

    for square, piece in board.piece_map().items():
        value = piece_values[piece.piece_type]
        x[square] = value if piece.color == chess.WHITE else -value

    x[64] = 1.0 if board.turn == chess.WHITE else -1.0
    x[65] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    x[66] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    x[67] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    x[68] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

    return torch.tensor(x, dtype=torch.float32)


def result_to_target(result, turn):
    if result == "1-0":
        white_value = 1.0
    elif result == "0-1":
        white_value = -1.0
    else:
        white_value = 0.0

    return white_value if turn == chess.WHITE else -white_value

class PGNMoveDataset(Dataset):
    def __init__(self, pgn_path, max_games=None, min_elo=None):
        self.samples = []

        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as pgn_file:
            game_count = 0
            progress_bar = tqdm(total=max_games, desc="Games loaded", unit="games")

            while True:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break

                headers = game.headers
                white_elo = self._parse_elo(headers.get("WhiteElo"))
                black_elo = self._parse_elo(headers.get("BlackElo"))

                if min_elo is not None:
                    if white_elo is None or black_elo is None:
                        continue
                    if white_elo < min_elo or black_elo < min_elo:
                        continue

                board = game.board()

                for move in game.mainline_moves():
                    x = board_to_tensor(board)
                    y = move_to_index(move)
                    self.samples.append((x, torch.tensor(y, dtype=torch.long)))
                    board.push(move)

                game_count += 1
                progress_bar.update(1)

                if max_games is not None and game_count >= max_games:
                    break

            progress_bar.close()

    def _parse_elo(self, elo_value):
        try:
            return int(elo_value)
        except (TypeError, ValueError):
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
    
def move_to_index(move):
    promotion_offset = {
        None: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
    }
    return (move.from_square * 64 + move.to_square) * 5 + promotion_offset[move.promotion]

class PGNDataset(Dataset):
    def __init__(
        self,
        pgn_path,
        max_games=500,
        min_elo=None,
    ):
        self.samples = []

        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as pgn_file:
            game_count = 0
            progress_bar = tqdm(total=max_games, desc="Games loaded", unit="games")

            while True:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break

                headers = game.headers
                result = headers.get("Result", "-")

                if result not in ["1-0", "0-1", "1/2-1/2"]:
                    continue

                white_elo = self._parse_elo(headers.get("WhiteElo"))
                black_elo = self._parse_elo(headers.get("BlackElo"))

                if min_elo is not None:
                    if white_elo is None or black_elo is None:
                        continue
                    if white_elo < min_elo or black_elo < min_elo:
                        continue

                board = game.board()

                for move in game.mainline_moves():
                    x = board_to_tensor(board)
                    y = result_to_target(result, board.turn)
                    self.samples.append((x, torch.tensor([y], dtype=torch.float32)))

                    board.push(move)

                game_count += 1
                progress_bar.update(1)

                if max_games is not None and game_count >= max_games:
                    break

            progress_bar.close()

    def _parse_elo(self, elo_value):
        try:
            return int(elo_value)
        except (TypeError, ValueError):
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]