import chess
import torch

from dqn_model import DQN
from train_dqn import select_action
from state_representation import board_to_tensor
from action_encoding import decode_move


class NOT_JAN_BOT:

    def __init__(self, model_path):
        self.model = DQN()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

    def select_move(self, board):
        action = select_action(board_to_tensor(board), board, 0)
        return decode_move(action)


if __name__ == "__main__":

    bot = NOT_JAN_BOT("trained_model.pt")

    board = chess.Board()

    print(bot.select_move(board))