import chess
BOARD_SIZE = 5
NUM_SQUARES = BOARD_SIZE * BOARD_SIZE
ACTION_SPACE = NUM_SQUARES * NUM_SQUARES

def square_to_index(square):
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    if file >= BOARD_SIZE or rank >= BOARD_SIZE:
        return None
    return rank * BOARD_SIZE + file

def index_to_square(index):
    file = index % BOARD_SIZE
    rank = index // BOARD_SIZE
    return chess.square(file, rank)

def encode_move(move):
    from_idx = square_to_index(move.from_square)
    to_idx = square_to_index(move.to_square)
    if from_idx is None or to_idx is None:
        return None
    return from_idx * NUM_SQUARES + to_idx

def decode_move(action_index):
    from_idx = action_index // NUM_SQUARES
    to_idx = action_index % NUM_SQUARES
    from_square = index_to_square(from_idx)
    to_square = index_to_square(to_idx)
    return chess.Move(from_square, to_square)

def get_legal_action_moves(board):
    legal_actions = []
    for move in board.legal_moves:
        encoded = encode_move(move)
        if encoded is not None:
            legal_actions.append(encoded)
    return legal_actions
    