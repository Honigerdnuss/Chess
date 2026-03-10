import random

INFINITY = 10000


def negamax_ab(board, depth, alpha, beta, evaluate_fn):
    if depth == 0 or board.is_game_over(claim_draw=True):
        return evaluate_fn(board)

    best = -INFINITY

    for move in board.legal_moves:
        board.push(move)
        score = -negamax_ab(board, depth - 1, -beta, -alpha, evaluate_fn)
        board.pop()

        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    return best


def choose_best_move_ab(board, depth, evaluate_fn):
    best_moves = []
    best_score = -INFINITY
    alpha = -INFINITY
    beta = INFINITY

    for move in board.legal_moves:
        board.push(move)
        score = -negamax_ab(board, depth - 1, -beta, -alpha, evaluate_fn)
        board.pop()

        if score > best_score:
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)

        if score > alpha:
            alpha = score

    return random.choice(best_moves)