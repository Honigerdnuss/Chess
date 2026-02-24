# eval_vs_random_uctnn.py
import random
import torch
import chess

from value_net import TinyValueNet
from uct_nn_agent import choose_move_uct_nn

def play_game(agent_white: bool, model, device, sims=200, max_plies=200):
    board = chess.Board()
    ply = 0
    while not board.is_game_over(claim_draw=True) and ply < max_plies:
        agent_turn = (board.turn == chess.WHITE and agent_white) or (board.turn == chess.BLACK and not agent_white)

        if agent_turn:
            mv = choose_move_uct_nn(board, model, device=device, sims=sims, c=1.4)
        else:
            mv = random.choice(list(board.legal_moves))

        board.push(mv)
        ply += 1

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return "draw"
    if outcome.winner == chess.WHITE:
        return "agent_win" if agent_white else "agent_loss"
    return "agent_loss" if agent_white else "agent_win"

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyValueNet().to(device)
    model.load_state_dict(torch.load("checkpoints/value_net.pt", map_location=device))
    model.eval()

    games = 100
    sims = 600

    stats = {"agent_win": 0, "agent_loss": 0, "draw": 0}
    for i in range(games):
        agent_white = (i % 2 == 0)
        res = play_game(agent_white, model, device, sims=sims)
        stats[res] += 1
        print(f"{i+1}/{games}: {res} | {stats}")

    total = sum(stats.values())
    print("\nFinal:", stats)
    print(f"Win rate vs random: {stats['agent_win']/total:.2%}")

if __name__ == "__main__":
    main()