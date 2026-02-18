import chess
import random
from viewer import SvgBoardViewer
import time

INFINITY = 10000
SEARCH_DEPTH = 4

piece_values = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0
}


board = chess.Board()
viewer = SvgBoardViewer()
viewer.update(board)

def evaluate_board(board) -> int: # Gives an evaluation of the board from the perspective of the player to move.
    if board.is_checkmate():
        return -INFINITY
    
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves() or board.can_claim_threefold_repetition():
        return 0
    
    score = 0
    for piece_type, val in piece_values.items():
        score += val * (len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK)))

    return score if board.turn == chess.WHITE else -score

def negamax_ab(board: chess.Board, depth: int, alpha: int, beta: int) -> int: # Evaluations are always from the perspective of the player to move.
    if depth == 0 or board.is_game_over(claim_draw=True):
        return evaluate_board(board)

    best = -INFINITY
    for move in board.legal_moves:
        board.push(move)
        score = -negamax_ab(board, depth - 1, -beta, -alpha)
        board.pop()

        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:  # cutoff
            break

    return best

def choose_best_move_ab(board: chess.Board, depth: int) -> chess.Move:
    best_moves = []
    best_score = -INFINITY
    alpha = -INFINITY
    beta = INFINITY

    for move in board.legal_moves:
        board.push(move)
        score = -negamax_ab(board, depth - 1, -beta, -alpha)
        board.pop()

        if score > best_score:
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)

        # Root-alpha verbessern (hilft Cutoffs in späteren Root-Zügen)
        if score > alpha:
            alpha = score

    return random.choice(best_moves)

# def choose_best_move(board) -> chess.Move:
#     best_moves = []
#     best_score = -INFINITY

#     for move in board.legal_moves:
#         board.push(move)
#         score = -evaluate_board(board)
#         board.pop()

#         if score > best_score:
#             best_score = score
#             best_moves = [move]
#         elif score == best_score:
#             best_moves.append(move)

#     return random.choice(best_moves)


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

    board.push(choose_best_move_ab(board, SEARCH_DEPTH))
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