# build_lichess_npz.py
"""
Convert a (huge) Lichess PGN dump (.pgn or .pgn.zst) into sharded .npz files
matching your current training format:

X       : (N, 13, 8, 8) float32   from encode.board_to_tensor(board)
y_from  : (N,) int64              move_encoding.encode_move(move)[0]
y_to    : (N,) int64              move_encoding.encode_move(move)[1]
y_promo : (N,) int64              move_encoding.encode_move(move)[2]
y_value : (N,) float32            in {-1, 0, +1} from side-to-move perspective BEFORE the move

Key fixes for your PGN:
- Your PGN does NOT include "Rated" or "Variant" tags.
  We infer rated from Event containing "Rated", and assume Standard if Variant missing.
"""

import os
import io
from dataclasses import dataclass
from typing import Optional, Tuple, Any, List

import numpy as np
import chess
import chess.pgn

from encode import board_to_tensor
from move_encoding import encode_move

# Optional dependency only if reading .zst
try:
    import zstandard as zstd
except ImportError:
    zstd = None


# -----------------------------
# Config
# -----------------------------
@dataclass
class FilterConfig:
    # Your file is standard chess but "Variant" tag may be missing -> assume Standard
    variant: str = "Standard"

    # Your file has no "Rated" header -> infer from Event ("Rated Classical game")
    rated_only: bool = True

    # Elo filtering (set None to disable)
    min_elo: Optional[int] = 1500
    max_elo_diff: Optional[int] = 800  # None to disable

    # Time-control filtering by base time in seconds (set None to disable)
    # Classical can be large; keep wide by default.
    min_base_time: Optional[int] = 60
    max_base_time: Optional[int] = 7200  # 2h

    # Minimum number of plies (half-moves) in mainline
    min_plies: Optional[int] = 20


# -----------------------------
# IO: open PGN stream
# -----------------------------
def open_pgn_text_stream(path: str) -> io.TextIOBase:
    """
    Returns a TEXT stream for .pgn or .pgn.zst (streaming decompression).
    """
    if path.endswith(".zst"):
        if zstd is None:
            raise RuntimeError("Install zstandard for .zst: pip install zstandard")
        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="")
    return open(path, "r", encoding="utf-8", errors="replace", newline="")


# -----------------------------
# Helpers
# -----------------------------
def safe_int(x: Any) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None


def parse_time_control(tc: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Lichess TimeControl: "600+8" -> (600, 8). "-" or missing -> (None, None)
    """
    if not tc or tc == "-" or "+" not in tc:
        return None, None
    base, inc = tc.split("+", 1)
    try:
        return int(base), int(inc)
    except ValueError:
        return None, None


def result_to_white_black_value(result_str: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Maps PGN result to (white_value, black_value)
    """
    if result_str == "1-0":
        return 1.0, -1.0
    if result_str == "0-1":
        return -1.0, 1.0
    if result_str == "1/2-1/2":
        return 0.0, 0.0
    return None, None


def passes_filters(headers: chess.pgn.Headers, cfg: FilterConfig) -> bool:
    # Variant: missing in your file -> assume Standard
    variant = headers.get("Variant", "Standard")
    if cfg.variant and variant != cfg.variant:
        return False

    # Rated: missing in your file -> infer from Event
    event = (headers.get("Event") or "").lower()
    if cfg.rated_only and ("rated" not in event):
        return False

    # Elo
    we = safe_int(headers.get("WhiteElo"))
    be = safe_int(headers.get("BlackElo"))

    if cfg.min_elo is not None:
        if we is None or be is None:
            return False
        if we < cfg.min_elo or be < cfg.min_elo:
            return False

    if cfg.max_elo_diff is not None and we is not None and be is not None:
        if abs(we - be) > cfg.max_elo_diff:
            return False

    # Time control
    base, _inc = parse_time_control(headers.get("TimeControl", ""))
    if cfg.min_base_time is not None and (base is None or base < cfg.min_base_time):
        return False
    if cfg.max_base_time is not None and (base is None or base > cfg.max_base_time):
        return False

    # Result
    wv, bv = result_to_white_black_value(headers.get("Result", ""))
    if wv is None:
        return False

    return True


# -----------------------------
# Writer: NPZ shards
# -----------------------------
class NPZShardWriter:
    def __init__(self, out_dir: str, shard_size_positions: int = 2_000):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.shard_size_positions = shard_size_positions

        self.shard_idx = 0
        self.reset()

    def reset(self):
        self.X_buf: List[np.ndarray] = []
        self.from_buf: List[int] = []
        self.to_buf: List[int] = []
        self.promo_buf: List[int] = []
        self.value_buf: List[float] = []

    def add(self, x: np.ndarray, move: chess.Move, value: float):
        f, t, p = encode_move(move)
        self.X_buf.append(x)
        self.from_buf.append(int(f))
        self.to_buf.append(int(t))
        self.promo_buf.append(int(p))
        self.value_buf.append(float(value))

        if len(self.X_buf) >= self.shard_size_positions:
            self.flush()

    def flush(self):
        if not self.X_buf:
            return

        X = np.stack(self.X_buf).astype(np.float32)   # (N,13,8,8)
        y_from = np.asarray(self.from_buf, dtype=np.int64)
        y_to = np.asarray(self.to_buf, dtype=np.int64)
        y_promo = np.asarray(self.promo_buf, dtype=np.int64)
        y_value = np.asarray(self.value_buf, dtype=np.float32)

        path = os.path.join(self.out_dir, f"shard_{self.shard_idx:05d}.npz")
        np.savez_compressed(
            path,
            X=X,
            y_from=y_from,
            y_to=y_to,
            y_promo=y_promo,
            y_value=y_value,
        )
        print(f"[WROTE] {path}  (N={X.shape[0]})")

        self.shard_idx += 1
        self.reset()

    def close(self):
        self.flush()


# -----------------------------
# Main conversion
# -----------------------------
def build_npz_dataset(
    pgn_path: str,
    out_dir: str,
    cfg: FilterConfig,
    shard_size_positions: int = 2_000,
    sample_every_n_plies: int = 1,
    max_positions_per_game: Optional[int] = None,
    progress_every_games: int = 5000,
) -> None:
    """
    Streams PGN and writes .npz shards.

    sample_every_n_plies:
      - 1: keep every ply
      - 2: keep every 2nd ply (cuts dataset ~half)

    max_positions_per_game:
      - None: all positions
      - e.g., 160: cap per game to control size
    """
    writer = NPZShardWriter(out_dir, shard_size_positions=shard_size_positions)

    total_games = 0
    kept_games = 0
    total_positions = 0
    bad_games = 0

    stream = open_pgn_text_stream(pgn_path)
    try:
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break

            total_games += 1
            headers = game.headers

            if not passes_filters(headers, cfg):
                continue

            moves = list(game.mainline_moves())
            if cfg.min_plies is not None and len(moves) < cfg.min_plies:
                continue

            wv, bv = result_to_white_black_value(headers.get("Result", ""))
            if wv is None:
                continue

            board = game.board()
            kept_games += 1
            pos_in_game = 0

            try:
                for ply_idx, move in enumerate(moves, start=1):
                    if sample_every_n_plies > 1 and (ply_idx % sample_every_n_plies != 0):
                        board.push(move)
                        continue

                    # legal-move sanity (rare PGN corruption)
                    if move not in board.legal_moves:
                        raise ValueError("Illegal move encountered (PGN corruption).")

                    # value from side-to-move perspective BEFORE move
                    v = wv if board.turn == chess.WHITE else bv

                    # encode
                    x = board_to_tensor(board)  # (13,8,8)

                    writer.add(x, move, v)
                    total_positions += 1
                    pos_in_game += 1

                    board.push(move)

                    if max_positions_per_game is not None and pos_in_game >= max_positions_per_game:
                        break

            except Exception:
                bad_games += 1
                # skip corrupted game and continue
                continue

            if progress_every_games and (total_games % progress_every_games == 0):
                print(
                    f"[PROGRESS] read={total_games} kept={kept_games} "
                    f"bad={bad_games} positions={total_positions}"
                )

    finally:
        stream.close()
        writer.close()

    print(f"[DONE] total_games={total_games} kept_games={kept_games} bad_games={bad_games} positions={total_positions}")
    print(f"[DONE] shards_written={writer.shard_idx}")


if __name__ == "__main__":
    # ---- EDIT THESE ----
    PGN_PATH = "lichess_db_standard_rated_2013-01.pgn"
    OUT_DIR = "lichess_npz"

    # Reasonable defaults for your file (which looks ~1500-1900 classical)
    cfg = FilterConfig(
        variant="Standard",
        rated_only=True,
        min_elo=1500,        # set to None to keep all ratings
        max_elo_diff=800,    # None to disable
        min_base_time=60,
        max_base_time=7200,
        min_plies=20,
    )

    build_npz_dataset(
        pgn_path=PGN_PATH,
        out_dir=OUT_DIR,
        cfg=cfg,
        shard_size_positions=2_000,
        sample_every_n_plies=3,       # reduces dataset size further for low-RAM machines
        max_positions_per_game=120,   # cap per game (set None for all)
        progress_every_games=5000,
    )
