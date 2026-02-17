import chess
import random
from viewer import SvgBoardViewer


board = chess.Board()
viewer = SvgBoardViewer()
viewer.update(board)

board.legal_moves

while not board.is_game_over(claim_draw=True):
    
    uci = viewer.wait_move()

    try:
        human_move = board.parse_uci(uci)
    except ValueError:
        print("Not valid:", uci)
        continue

    if human_move not in board.legal_moves:
        print("Not legal:", uci)
        continue

    board.push(human_move)
    viewer.update(board)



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
        