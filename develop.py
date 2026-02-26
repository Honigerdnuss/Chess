import chess
import random


board = chess.Board()

piece_value = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN:9,
    chess.KING: 0
}

def smart_easy_black_move(board):
    best_action = None
    best_value = -1

    for move in board.legal_moves:
        if board.is_capture(move):
            captured_piece = board.piece_at(move.to_square)
            if captured_piece:
                value = piece_value[captured_piece.piece_type]
                if value > best_value:
                    best_value = value
                    best_action = move
    if best_action:
        return best_action
     
    return random.choice(list(board.legal_moves))

def random_white_move(board):
    return random.choice(list(board.legal_moves))

print ("Initial Board:")
print (board)
print("\n\n")

while not board.is_game_over():
    white_move = random_white_move(board)
    board.push(white_move)
    print("white played : ", white_move)
    print (board)
    print ("\n\n")
    if board.is_game_over():
        break
    black_move = smart_easy_black_move(board)
    board.push(black_move)

    print ("Black played: ", black_move)
    print (board)
    print ("\n")

print ("Game is over les gens")
print("The winner is: ",board.result())
