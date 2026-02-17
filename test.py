import chess
import random

board = chess.Board()

board.legal_moves

while not board.is_game_over(claim_draw=True):
    
    s = input("Move (SAN): ").strip()

    try:
        move = board.parse_san(s)
    except ValueError:
        print("Unvalid SAN-Notation.")
    else:
        board.push(move)
        print("OK:", s)

    print("\n\n")
    print(board)
    print("\n\n")



    board.push(random.choice(list(board.legal_moves)))
    print(board)

outcome = board.outcome(claim_draw=True)
if outcome is not None:
    if outcome.winner is None:
        print("Draw")
    elif outcome.winner is chess.WHITE:
        print("White wins")
    else:
        print("Black wins")
        