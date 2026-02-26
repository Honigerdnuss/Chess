# mcts_puct.py
import math
import chess
import numpy as np
import torch

from move_encoding import encode_moves

# ============================================================
# CONFIG: Heuristic prior blend (early-strength / less random)
# ============================================================
HEURISTIC_ALPHA = 0.20   # 0.0 = off, 0.1–0.35 reasonable
CAPTURE_SCALE   = 1.00
CHECK_BONUS     = 0.35
PROMO_BONUS     = 0.80

PIECE_VALUE = {
    chess.PAWN:   1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK:   5,
    chess.QUEEN:  9,
    chess.KING:   0,
}

# ============================================================
# CONFIG: Draw contempt (discourage draw loops)
# ============================================================
DRAW_CONTEMPT = -0.05    # 0.0 = off, try -0.02 to -0.10

# ============================================================
# CONFIG: Root Dirichlet noise (encourage exploration/variety)
# ============================================================
DIRICHLET_EPS   = 0.25   # mixing weight, 0.10–0.30 typical
DIRICHLET_ALPHA = 0.30   # lower => spikier noise
# ============================================================


class Node:
    __slots__ = ("board_fen", "parent", "move_from_parent",
                 "P", "N", "W", "Q", "children", "expanded")

    def __init__(self, board: chess.Board, parent=None, move_from_parent=None):
        self.board_fen = board.fen()
        self.parent = parent
        self.move_from_parent = move_from_parent

        # move_uci -> stats
        self.P = {}         # priors
        self.N = {}         # visit counts
        self.W = {}         # total value
        self.Q = {}         # mean value
        self.children = {}  # move_uci -> Node
        self.expanded = False

    def board(self) -> chess.Board:
        return chess.Board(self.board_fen)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-12)


def _heuristic_logits(board: chess.Board, legal_moves: list[chess.Move]) -> np.ndarray:
    """
    Produce heuristic "logits" for moves, then we softmax them into P_heur.

    Heuristics:
      - Captures: MVV-LVA-ish (prefer valuable victim with low-value attacker)
      - Checks: small bonus
      - Promotions: bonus
    """
    logits = np.zeros((len(legal_moves),), dtype=np.float32)

    for i, mv in enumerate(legal_moves):
        score = 0.0

        # Captures (including en passant)
        if board.is_capture(mv):
            attacker = board.piece_at(mv.from_square)
            attacker_v = PIECE_VALUE.get(attacker.piece_type, 0) if attacker else 0

            if board.is_en_passant(mv):
                victim_v = PIECE_VALUE[chess.PAWN]
            else:
                victim = board.piece_at(mv.to_square)
                victim_v = PIECE_VALUE.get(victim.piece_type, 0) if victim else 0

            # MVV-LVA-ish
            score += CAPTURE_SCALE * (2.0 * victim_v - 0.5 * attacker_v)

        # Checks
        if board.gives_check(mv):
            score += CHECK_BONUS

        # Promotions
        if mv.promotion is not None:
            promo_v = PIECE_VALUE.get(mv.promotion, 0)
            score += PROMO_BONUS + 0.05 * promo_v

        logits[i] = score

    return logits


@torch.no_grad()
def evaluate_and_expand(node: Node, net, board_to_tensor, device: str) -> float:
    """
    Expand node with priors and return value v from *side-to-move* at this node.
    """
    board = node.board()

    # terminal
    if board.is_game_over(claim_draw=True):
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            return float(DRAW_CONTEMPT)
        return 1.0 if outcome.winner == board.turn else -1.0

    legal = list(board.legal_moves)
    if not legal:
        return float(DRAW_CONTEMPT)

    # NN eval
    x = board_to_tensor(board)
    x = torch.from_numpy(x).float().unsqueeze(0).to(device)  # (1,C,8,8)
    state_emb, v = net(x)
    v = float(v.item())

    # NN priors over legal moves
    from_sq, to_sq, promo = encode_moves(legal, device=device)  # (M,)
    nn_logits = net.policy_logits(state_emb, from_sq, to_sq, promo).squeeze(0).detach().cpu().numpy()
    P_net = _softmax(nn_logits)

    # Heuristic priors
    if HEURISTIC_ALPHA > 0.0:
        h_logits = _heuristic_logits(board, legal)
        P_heur = _softmax(h_logits)

        # Blend and renormalize
        P = (1.0 - HEURISTIC_ALPHA) * P_net + HEURISTIC_ALPHA * P_heur
        P = P / (np.sum(P) + 1e-12)
    else:
        P = P_net

    node.P.clear(); node.N.clear(); node.W.clear(); node.Q.clear()
    for mv, p in zip(legal, P):
        u = mv.uci()
        node.P[u] = float(p)
        node.N[u] = 0
        node.W[u] = 0.0
        node.Q[u] = 0.0

    node.expanded = True
    return v


def _apply_dirichlet_noise_to_root(root: Node):
    """
    AlphaZero-style: P' = (1-eps)*P + eps*Dir(alpha)
    Applied only at the root to encourage exploration.
    """
    if DIRICHLET_EPS <= 0.0:
        return
    if len(root.P) <= 1:
        return

    moves = list(root.P.keys())
    noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(moves)).astype(np.float32)

    for m, n in zip(moves, noise):
        root.P[m] = (1.0 - DIRICHLET_EPS) * root.P[m] + DIRICHLET_EPS * float(n)

    s = sum(root.P.values())
    for m in moves:
        root.P[m] /= (s + 1e-12)


def select_puct(node: Node, c_puct: float) -> str:
    total_N = sum(node.N.values()) + 1e-8
    sqrt_total = math.sqrt(total_N)

    best_u = None
    best_score = -1e18

    for u, p in node.P.items():
        q = node.Q[u]
        n = node.N[u]
        score = q + c_puct * p * (sqrt_total / (1.0 + n))
        if score > best_score:
            best_score = score
            best_u = u

    return best_u


def backup(path: list[Node], leaf_value: float):
    """
    Backprop leaf_value up the path.
    leaf_value is from the perspective of side-to-move at the leaf.
    Each ply up flips sign (because perspective changes).
    """
    v = leaf_value
    for i in range(len(path) - 1, 0, -1):
        child = path[i]
        parent = path[i - 1]
        mv = child.move_from_parent

        parent.N[mv] += 1
        parent.W[mv] += v
        parent.Q[mv] = parent.W[mv] / parent.N[mv]

        v = -v


def run_mcts(root: Node, net, board_to_tensor, device: str, sims: int = 200, c_puct: float = 1.5):
    # expand root once
    if not root.expanded:
        _ = evaluate_and_expand(root, net, board_to_tensor, device)

    # apply root exploration noise
    _apply_dirichlet_noise_to_root(root)

    for _ in range(sims):
        node = root
        path = [node]

        # Selection
        while node.expanded:
            board = node.board()
            if board.is_game_over(claim_draw=True):
                break

            mv_uci = select_puct(node, c_puct)
            mv = chess.Move.from_uci(mv_uci)
            board.push(mv)

            if mv_uci not in node.children:
                node.children[mv_uci] = Node(board, parent=node, move_from_parent=mv_uci)

            node = node.children[mv_uci]
            path.append(node)

            if not node.expanded:
                break

        # Expand/Evaluate leaf
        leaf_v = evaluate_and_expand(node, net, board_to_tensor, device)

        # Backup
        backup(path, leaf_v)


def policy_from_visits(root: Node, temperature: float = 1.0) -> tuple[list[str], np.ndarray]:
    moves = list(root.N.keys())
    visits = np.array([root.N[u] for u in moves], dtype=np.float32)

    if len(moves) == 0:
        return [], np.zeros((0,), dtype=np.float32)

    if temperature <= 1e-8:
        pi = np.zeros_like(visits)
        pi[int(np.argmax(visits))] = 1.0
        return moves, pi

    visits = np.power(visits + 1e-8, 1.0 / temperature)
    pi = visits / (np.sum(visits) + 1e-12)
    return moves, pi.astype(np.float32)