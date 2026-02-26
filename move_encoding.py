# move_encoding.py
import chess
import torch

PROMO_TO_ID = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4,
}
NUM_PROMO = 5  # None + 4 promotions

def encode_move(move: chess.Move) -> tuple[int, int, int]:
    return (move.from_square, move.to_square, PROMO_TO_ID.get(move.promotion, 0))

def encode_moves(moves: list[chess.Move], device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not moves:
        from_sq = torch.empty((0,), dtype=torch.long, device=device)
        to_sq   = torch.empty((0,), dtype=torch.long, device=device)
        promo   = torch.empty((0,), dtype=torch.long, device=device)
        return from_sq, to_sq, promo

    fs, ts, ps = zip(*(encode_move(m) for m in moves))
    from_sq = torch.tensor(fs, dtype=torch.long, device=device)
    to_sq   = torch.tensor(ts, dtype=torch.long, device=device)
    promo   = torch.tensor(ps, dtype=torch.long, device=device)
    return from_sq, to_sq, promo