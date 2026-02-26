# from env_chess import ChessEnv
# import random

# env = ChessEnv()

# state = env.reset()
# env.render()

# done = False

# while not done:
#     legal_moves = env.get_legal_moves()
#     move = random.choice(legal_moves)

#     state, reward, done = env.step(move)

#     env.render()

# print("Game ended with reward:", reward)

# from env_chess import ChessEnv
# from state_representation import board_to_tensor

# env = ChessEnv()
# board = env.reset()
# tensor = board_to_tensor(board)
# print("Tensor shape:", tensor.shape)
# print("White pawns channel:")
# print(tensor[0])
import torch 
from dqn_model import DQN

model = DQN()
dummy_input = torch.randn(1, 12, 8, 8)
output = model(dummy_input)
print(output.shape)