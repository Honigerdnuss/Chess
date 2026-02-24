# uct_nn_agent.py
import math
import chess
import numpy as np
import torch
from dataclasses import dataclass
from encode import board_to_tensor

def terminal_value(board: chess.Board) -> float | None:
    # value from perspective of side-to-move
    if board.is_checkmate():
        return -1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0
    return None

@torch.no_grad()
def value_of(model, board: chess.Board, device: str) -> float:
    """
    Returns v(s) in [-1,1] from the perspective of side-to-move.
    """
    x = torch.from_numpy(board_to_tensor(board)).unsqueeze(0).to(device)
    v = float(model(x).item())
    return v

@dataclass
class Node:
    N: int
    W: float
    children: dict           # move_uci -> Node
    untried: list            # list of move_uci

def new_node(board: chess.Board) -> Node:
    return Node(
        N=0,
        W=0.0,
        children={},
        untried=[mv.uci() for mv in board.legal_moves],
    )

def uct_score(parent_N: int, child: Node, c: float) -> float:
    Q = child.W / child.N if child.N > 0 else 0.0
    U = c * math.sqrt(math.log(parent_N + 1e-12) / (child.N + 1e-12))
    return Q + U

def select_child(node: Node, c: float) -> str:
    best_move = None
    best = None
    for m, ch in node.children.items():
        s = uct_score(node.N, ch, c)
        if best is None or s > best:
            best = s
            best_move = m
    return best_move

def simulate(board: chess.Board, node: Node, model, device: str, c: float) -> float:
    """
    One simulation. Returns value from perspective of side-to-move at `node`.
    """
    tv = terminal_value(board)
    if tv is not None:
        node.N += 1
        node.W += tv
        return tv

    # Expand
    if node.untried:
        move_uci = node.untried.pop()
        mv = chess.Move.from_uci(move_uci)
        board.push(mv)

        child = new_node(board)
        node.children[move_uci] = child

        # Leaf eval by NN from child's perspective
        v_child = value_of(model, board, device)

        board.pop()

        v = -v_child  # flip to current node perspective
        node.N += 1
        node.W += v
        return v

    # Select
    move_uci = select_child(node, c)
    mv = chess.Move.from_uci(move_uci)
    board.push(mv)

    child = node.children[move_uci]
    v_child = simulate(board, child, model, device, c)

    board.pop()

    v = -v_child
    node.N += 1
    node.W += v
    return v

def choose_move_uct_nn(board: chess.Board, model, device="cpu", sims=200, c=1.4) -> chess.Move:
    root = new_node(board)
    for _ in range(sims):
        simulate(board, root, model, device, c)

    if not root.children:
        return list(board.legal_moves)[0]

    # choose by max visit
    best_move_uci = max(root.children.items(), key=lambda kv: kv[1].N)[0]
    return chess.Move.from_uci(best_move_uci)