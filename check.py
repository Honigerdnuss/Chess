from mini_env_chess import mini_env
from mini_action_encoding import get_legal_action_moves

env = mini_env()
board = env.reset()

print(board)
print(get_legal_action_moves(board))