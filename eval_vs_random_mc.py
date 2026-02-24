# eval_vs_random_uct.py
import random
import chess
from uct_agent import choose_move_uct


def play_game(agent_white: bool, sims: int, c: float, max_plies: int = 200):
    board = chess.Board()
    ply = 0

    while not board.is_game_over(claim_draw=True) and ply < max_plies:
        agent_turn = (board.turn == chess.WHITE and agent_white) or (board.turn == chess.BLACK and not agent_white)

        if agent_turn:
            mv = choose_move_uct(board, sims=sims, c=c)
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
    games = 5
    sims = 200    # try 200–1000 depending on speed
    c = 1.4

    stats = {"agent_win": 0, "agent_loss": 0, "draw": 0}
    for i in range(games):
        agent_white = (i % 2 == 0)
        res = play_game(agent_white, sims=sims, c=c)
        stats[res] += 1
        print(f"Game {i+1}/{games}: {res} | stats={stats}")

    total = sum(stats.values())
    print("\n=== Final ===")
    print(f"Games: {total} | sims/move={sims} | c={c}")
    print(stats)
    print(f"Win rate vs random: {stats['agent_win']/total:.2%} (draws separate)")


if __name__ == "__main__":
    main()