import chess
from dqn_model import DQN
import torch
from train_dqn import train_step
from state_representation import board_to_tensor

class NOT_JAN_BOT:
    def __init__(self, model_path):
        self.model = DQN()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))

    def select_move(self, board):
        train_step(board_to_tensor(board), board, 0)