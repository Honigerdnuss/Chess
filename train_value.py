# train_value.py
import os
import random
import numpy as np
import torch
import chess

from encode import board_to_tensor
from value_net import TinyValueNet

def outcome_to_value(outcome: chess.Outcome | None) -> float:
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0

def generate_random_game(max_plies=200):
    board = chess.Board()
    states = []
    players = []  # +1 if white to move at that state, -1 if black to move

    ply = 0
    while not board.is_game_over(claim_draw=True) and ply < max_plies:
        states.append(board_to_tensor(board))
        players.append(1.0 if board.turn == chess.WHITE else -1.0)

        mv = random.choice(list(board.legal_moves))
        board.push(mv)
        ply += 1

    z_white = outcome_to_value(board.outcome(claim_draw=True))
    # target from side-to-move perspective at each stored state:
    # if white-to-move => z_white; if black-to-move => -z_white
    targets = [z_white * p for p in players]
    return states, targets

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyValueNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)

    games = 200          # increase later (e.g., 2000+)
    max_plies = 120
    batch_size = 64
    epochs = 3

    # Build dataset
    X = []
    y = []
    for g in range(games):
        s, t = generate_random_game(max_plies=max_plies)
        X.extend(s)
        y.extend(t)
        if (g + 1) % 50 == 0:
            print(f"Generated {g+1}/{games} games | samples={len(X)}")

    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.float32)

    # Train
    model.train()
    n = len(X)
    idx = np.arange(n)

    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        total_loss = 0.0
        steps = 0

        for start in range(0, n, batch_size):
            batch = idx[start:start+batch_size]
            xb = torch.from_numpy(X[batch]).to(device)
            yb = torch.from_numpy(y[batch]).to(device)

            pred = model(xb)
            loss = torch.nn.functional.mse_loss(pred, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += float(loss.item())
            steps += 1

        print(f"Epoch {ep}/{epochs} | MSE={total_loss/steps:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/value_net.pt")
    print("Saved: checkpoints/value_net.pt")

if __name__ == "__main__":
    main()