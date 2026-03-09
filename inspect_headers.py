# inspect_headers.py
import io
import chess.pgn

def open_pgn(path: str):
    if path.endswith(".zst"):
        import zstandard as zstd
        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="")
    return open(path, "r", encoding="utf-8", errors="replace", newline="")

pgn_path = "lichess_db_standard_rated_2013-01.pgn"  # change me

with open_pgn(pgn_path) as f:
    for i in range(3):
        g = chess.pgn.read_game(f)
        if g is None:
            break
        print(f"\n=== GAME {i+1} ===")
        for k, v in g.headers.items():
            print(k, "=", v)