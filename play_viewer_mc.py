import time
import chess
import random
from viewer import SvgBoardViewer
from mc_agent import choose_move_monte_carlo

board = chess.Board()
viewer = SvgBoardViewer()
viewer.update(board)

# Tune (higher = stronger but slower)
playouts_per_move = 25
max_candidates = 20

# Choose who the agent is
agent_plays_black = True   # if True: you play White vs agent Black
# agent_plays_black = False  # agent plays White, you play Black

while not board.is_game_over(claim_draw=True):

    if board.turn == chess.WHITE:
        if agent_plays_black:
            # human plays white
            uci = viewer.wait_move()
            mv = board.parse_uci(uci)
            if mv not in board.legal_moves:
                print("Illegal move:", uci)
                continue
        else:
            # agent plays white
            mv = choose_move_monte_carlo(board, playouts_per_move=playouts_per_move, max_candidates=max_candidates)
            print("Agent (White):", mv.uci())

    else:  # black to move
        if agent_plays_black:
            mv = choose_move_monte_carlo(board, playouts_per_move=playouts_per_move, max_candidates=max_candidates)
            print("Agent (Black):", mv.uci())
        else:
            uci = viewer.wait_move()
            mv = board.parse_uci(uci)
            if mv not in board.legal_moves:
                print("Illegal move:", uci)
                continue

    board.push(mv)
    viewer.update(board)

print("Final result:", board.result(claim_draw=True))
time.sleep(0.3)
viewer.close()