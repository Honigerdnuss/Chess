# eval_vs_random_puct.py
import random
import numpy as np
import torch
import chess

from encode import board_to_tensor
from dual_net import DualHeadNet
from mcts_puct import Node, run_mcts, policy_from_visits

# =========================
# CONFIG (edit here only)
# =========================
CHECKPOINT_PATH = "checkpoints/dual_puct_iter10.pt"  # <-- change this
GAMES = 10
SIMS_PER_MOVE = 20
C_PUCT = 1.5
MAX_PLIES = 200
TEMPERATURE = 0.1  # 0.0 = always argmax; 0.1 is usually fine

# Optional: deterministic-ish runs
SEED = 123
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =========================

def load_net(device: str):
    in_channels = int(board_to_tensor(chess.Board()).shape[0])
    net = DualHeadNet(in_channels=in_channels, hidden=128, move_emb=64).to(device)
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        print(f"[load] missing keys (initialized from defaults): {missing}")
    if unexpected:
        print(f"[load] unexpected keys (ignored): {unexpected}")
    net.eval()
    return net

def pick_random_move(board: chess.Board) -> chess.Move:
    return random.choice(list(board.legal_moves))

def pick_puct_move(board: chess.Board, net, device: str):
    root = Node(board)
    run_mcts(root, net, board_to_tensor, device=device, sims=SIMS_PER_MOVE, c_puct=C_PUCT)
    moves_uci, pi = policy_from_visits(root, temperature=TEMPERATURE)

    if not moves_uci:
        return None

    # If temp is basically 0 -> greedy
    if TEMPERATURE <= 1e-8:
        mv_uci = moves_uci[int(np.argmax(pi))]
        return chess.Move.from_uci(mv_uci)

    # Sample from pi
    r = random.random()
    s = 0.0
    for u, p in zip(moves_uci, pi):
        s += float(p)
        if r <= s:
            return chess.Move.from_uci(u)
    return chess.Move.from_uci(moves_uci[-1])

def outcome_wdl_for_puct(outcome: chess.Outcome | None, puct_plays_white: bool) -> str:
    """
    Returns "W", "D", or "L" from PUCT agent perspective.
    """
    if outcome is None or outcome.winner is None:
        return "D"
    winner_is_white = (outcome.winner == chess.WHITE)
    if puct_plays_white:
        return "W" if winner_is_white else "L"
    else:
        return "W" if not winner_is_white else "L"

def play_game(net, device: str, puct_plays_white: bool):
    board = chess.Board()
    plies = 0

    while not board.is_game_over(claim_draw=True) and plies < MAX_PLIES:
        is_white_turn = (board.turn == chess.WHITE)
        puct_turn = (is_white_turn and puct_plays_white) or ((not is_white_turn) and (not puct_plays_white))

        if puct_turn:
            mv = pick_puct_move(board, net, device)
            if mv is None:
                break
        else:
            mv = pick_random_move(board)

        board.push(mv)
        plies += 1

    return board.outcome(claim_draw=True), plies

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(device)

    W = D = L = 0
    total_plies = 0

    # Half games as White, half as Black
    g_white = GAMES // 2
    g_black = GAMES - g_white

    for _ in range(g_white):
        outcome, plies = play_game(net, device, puct_plays_white=True)
        total_plies += plies
        r = outcome_wdl_for_puct(outcome, puct_plays_white=True)
        if r == "W": W += 1
        elif r == "L": L += 1
        else: D += 1

    for _ in range(g_black):
        outcome, plies = play_game(net, device, puct_plays_white=False)
        total_plies += plies
        r = outcome_wdl_for_puct(outcome, puct_plays_white=False)
        if r == "W": W += 1
        elif r == "L": L += 1
        else: D += 1

    games = GAMES
    print("\n=== Eval vs Random ===")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Games: {games} | sims/move: {SIMS_PER_MOVE} | c_puct: {C_PUCT} | temp: {TEMPERATURE}")
    print(f"W/D/L: {W}/{D}/{L}")
    print(f"Score (W+0.5D): {(W + 0.5*D)/games:.3f}")
    print(f"Avg plies: {total_plies/games:.1f}")

if __name__ == "__main__":
    main()
