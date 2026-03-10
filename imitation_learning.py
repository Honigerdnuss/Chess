import chess
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import bots
from pgn_dataset import PGNMoveDataset, board_to_tensor, move_to_index


def legal_move_score(logits, move):
    return logits[move_to_index(move)].item()


class PolicyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(69, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 64 * 64 * 5),
        )

    def forward(self, x):
        return self.model(x)


class ImitationBot(bots.Bot):
    def __init__(self, model_path, name="ImitationBot"):
        super().__init__(name)
        self.device = "cpu"
        self.model = PolicyNet().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def select_move(self, board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available.")

        x = board_to_tensor(board).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)[0]

        best_move = None
        best_score = float("-inf")

        for move in legal_moves:
            score = legal_move_score(logits, move)
            if score > best_score:
                best_score = score
                best_move = move

        return best_move


def train_imitation_model(
    pgn_path,
    model_path="policy_net.pt",
    max_games=5000,
    min_elo=1800,
    epochs=5,
    batch_size=64,
    lr=1e-3,
):
    device = "cpu"

    dataset = PGNMoveDataset(
        pgn_path=pgn_path,
        max_games=max_games,
        min_elo=min_elo,
    )

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = PolicyNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    print("Samples:", len(dataset))

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch")

        for x_batch, y_batch in progress_bar:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = loss_fn(logits, y_batch)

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


if __name__ == "__main__":
    train_imitation_model(
        pgn_path="games.pgn",
        model_path="policy_net.pt",
        max_games=100000,
        min_elo=1800,
        epochs=20,
        batch_size=64,
        lr=1e-3,
    )