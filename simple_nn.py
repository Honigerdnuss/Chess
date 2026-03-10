import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from bots import Bot
import pgn_dataset
import alpha_beta


class EvalNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(69, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 1),
            torch.nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


def train_model(
    pgn_path,
    model_path="eval_net.pt",
    max_games=None,
    min_elo=1500,
    epochs=5,
    batch_size=64,
    lr=1e-3
):
    dataset = pgn_dataset.PGNDataset(
        pgn_path,
        max_games=max_games,
        min_elo=min_elo
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = EvalNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.SmoothL1Loss()

    print(f"Samples: {len(dataset)}")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch")

        for x_batch, y_batch in progress_bar:
            pred = model(x_batch)
            loss = loss_fn(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(x_batch)
            avg_loss = total_loss / len(dataset)
            progress_bar.set_postfix(loss=f"{avg_loss:.4f}")

        progress_bar.close()

    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    return model


class NeuralEvalBot(Bot):
    def __init__(self, model_path, name="NeuralEvalBot", depth=2):
        super().__init__(name)
        self.depth = depth
        self.model = EvalNet()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

    def evaluate_board(self, board):
        if board.is_checkmate():
            return -alpha_beta.INFINITY

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.can_claim_threefold_repetition()
        ):
            return 0

        x = pgn_dataset.board_to_tensor(board).unsqueeze(0)

        with torch.no_grad():
            value = self.model(x).item()

        return int(value * 1000)

    def select_move(self, board):
        return alpha_beta.choose_best_move_ab(board, self.depth, self.evaluate_board)


if __name__ == "__main__":
    train_model(
        pgn_path="games.pgn",
        model_path="eval_net.pt",
        max_games=50000,
        min_elo=1500,
        epochs=30,
        batch_size=64,
        lr=1e-3
    )