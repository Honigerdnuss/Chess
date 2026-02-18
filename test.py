import chess
import random
from viewer import SvgBoardViewer
import time


board = chess.Board()
viewer = SvgBoardViewer()
viewer.update(board)

while not board.is_game_over(claim_draw=True):

    uci = viewer.wait_move()

    # if not viewer.is_legal_uci(board, uci):
    #     print("Not legal move: ", uci)
    #     continue

    human_move = board.parse_uci(uci)

    board.push(human_move)
    viewer.update(board)

    if board.is_game_over(claim_draw=True):
        break

    board.push(random.choice(list(board.legal_moves)))
    viewer.update(board)

outcome = board.outcome(claim_draw=True)
if outcome is not None:
    if outcome.winner is None:
        print("Draw")
    elif outcome.winner is chess.WHITE:
        print("White wins")
    else:
        print("Black wins")


time.sleep(0.3)
viewer.close()