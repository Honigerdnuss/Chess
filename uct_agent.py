# uct_agent.py
import math
import random
import chess


def terminal_value(board: chess.Board) -> float | None:
    """Value from the perspective of the side to move."""
    if board.is_checkmate():
        return -1.0  # side to move is checkmated => losing
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0
    return None


PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

def heuristic_move_score(board: chess.Board, mv: chess.Move) -> float:
    """
    Lightweight move scoring for rollouts.
    Higher is better for the side to move.
    """
    score = 0.0

    # Captures (MVV-ish): captured value - small penalty for moving valuable piece
    if board.is_capture(mv):
        captured = board.piece_at(mv.to_square)
        if captured is not None:
            score += 10.0 * PIECE_VALUE[captured.piece_type]

        mover = board.piece_at(mv.from_square)
        if mover is not None:
            score -= 0.5 * PIECE_VALUE[mover.piece_type]

    # Promotions are very strong
    if mv.promotion is not None:
        score += 50.0

    # Give a small bonus for giving check
    board.push(mv)
    if board.is_check():
        score += 2.0
    board.pop()

    return score

def heuristic_rollout(board: chess.Board, max_plies: int = 120) -> float:
    """
    Heuristic playout from current board.
    Returns value from the perspective of the player to move at the START.
    Uses a biased random policy: sample from top moves.
    """
    start_turn = board.turn
    ply = 0

    while True:
        tv = terminal_value(board)
        if tv is not None:
            return tv if board.turn == start_turn else -tv

        if ply >= max_plies:
            return 0.0

        moves = list(board.legal_moves)
        if not moves:
            return 0.0

        # Score and pick from top-K to keep it stochastic but smarter than random
        scored = [(heuristic_move_score(board, mv), mv) for mv in moves]
        scored.sort(key=lambda x: x[0], reverse=True)

        K = min(6, len(scored))  # choose among top 6
        _, chosen = random.choice(scored[:K])

        board.push(chosen)
        ply += 1


class UCTNode:
    __slots__ = ("N", "W", "children", "untried_moves")

    def __init__(self, board: chess.Board):
        self.N = 0                  # visits to this node
        self.W = 0.0                # total value from perspective of player to move at this node
        self.children = {}          # move_uci -> UCTNode
        self.untried_moves = [mv.uci() for mv in board.legal_moves]


def uct_select_child(node: UCTNode, c: float) -> str:
    """
    Pick child move using UCT:
    argmax_a [ Q + c * sqrt(log(N_parent)/(1 + N_child)) ]
    Values are from the node's player-to-move perspective.
    """
    assert node.N > 0

    best_move_uci = None
    best_score = None

    logN = math.log(node.N + 1e-12)

    for move_uci, child in node.children.items():
        # exploitation
        Q = child.W / child.N if child.N > 0 else 0.0
        # exploration
        U = c * math.sqrt(logN / (child.N + 1e-12))
        score = Q + U

        if best_score is None or score > best_score:
            best_score = score
            best_move_uci = move_uci

    return best_move_uci


def uct_simulate(
    board: chess.Board,
    node: UCTNode,
    c: float,
    rollout_max_plies: int,
) -> float:
    """
    One UCT simulation starting at (board, node).
    Returns value from the perspective of the player to move at THIS node.
    """
    tv = terminal_value(board)
    if tv is not None:
        node.N += 1
        node.W += tv
        return tv

    # Expansion: if there are untried moves, pick one and create a child
    if node.untried_moves:
        move_uci = node.untried_moves.pop()
        mv = chess.Move.from_uci(move_uci)
        board.push(mv)

        child = UCTNode(board)
        node.children[move_uci] = child

        # Rollout on a COPY so the main board is not corrupted
        v_child = heuristic_rollout(board.copy(stack=False), max_plies=rollout_max_plies)

        board.pop()

        # Convert to current node perspective (sign flip each ply)
        v = -v_child

        node.N += 1
        node.W += v
        return v

    # Selection: choose best child and recurse
    move_uci = uct_select_child(node, c)
    mv = chess.Move.from_uci(move_uci)
    board.push(mv)

    child = node.children[move_uci]
    v_child = uct_simulate(board, child, c, rollout_max_plies)

    board.pop()

    v = -v_child
    node.N += 1
    node.W += v
    return v


def choose_move_uct(
    board: chess.Board,
    sims: int = 20,#300
    c: float = 1.4,
    rollout_max_plies: int = 40, #80
) -> chess.Move:
    """
    Run UCT from the current position and return the move with highest visit count.
    """
    root = UCTNode(board)

    for _ in range(sims):
        # IMPORTANT: Each simulation must start from the root position.
        # We use push/pop within uct_simulate, so board returns cleanly.
        uct_simulate(board, root, c, rollout_max_plies)

    # pick move with max visits
    if not root.children:
        # No legal moves / terminal
        return random.choice(list(board.legal_moves))

    best_move_uci = max(root.children.items(), key=lambda kv: kv[1].N)[0]
    return chess.Move.from_uci(best_move_uci)