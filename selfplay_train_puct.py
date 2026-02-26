# selfplay_train_puct.py
import os
import random
import numpy as np
import torch
import chess

from encode import board_to_tensor
from dual_net import DualHeadNet
from mcts_puct import Node, run_mcts, policy_from_visits
from move_encoding import encode_moves

def outcome_to_z_white(outcome: chess.Outcome | None) -> float:
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0

def sample_move(moves_uci: list[str], pi: np.ndarray) -> str:
    r = random.random()
    s = 0.0
    for u, p in zip(moves_uci, pi):
        s += float(p)
        if r <= s:
            return u
    return moves_uci[-1]

@torch.no_grad()
def generate_selfplay_game(
    net,
    device: str,
    sims_per_move: int = 200,
    c_puct: float = 1.5,
    max_plies: int = 160,
    temp_moves: int = 10,
):
    net.eval()
    board = chess.Board()
    samples = []
    ply = 0

    while not board.is_game_over(claim_draw=True) and ply < max_plies:
        root = Node(board)
        run_mcts(root, net, board_to_tensor, device=device, sims=sims_per_move, c_puct=c_puct)

        temperature = 1.0 if ply < temp_moves else 0.1
        moves_uci, pi = policy_from_visits(root, temperature=temperature)

        if not moves_uci:
            break

        samples.append({
            "x": board_to_tensor(board).astype(np.float32),
            "moves_uci": moves_uci,
            "pi": pi.astype(np.float32),
            "player": 1.0 if board.turn == chess.WHITE else -1.0,
        })

        mv_uci = sample_move(moves_uci, pi)
        board.push(chess.Move.from_uci(mv_uci))
        ply += 1

    z_white = outcome_to_z_white(board.outcome(claim_draw=True))
    for s in samples:
        s["z"] = float(z_white * s["player"])
    return samples

def policy_loss_for_sample(net, state_emb_1, moves_uci: list[str], pi: np.ndarray, device: str) -> torch.Tensor:
    moves = [chess.Move.from_uci(u) for u in moves_uci]
    from_sq, to_sq, promo = encode_moves(moves, device=device)  # (M,)
    logits = net.policy_logits(state_emb_1, from_sq, to_sq, promo).squeeze(0)  # (M,)
    log_probs = torch.log_softmax(logits, dim=-1)

    target = torch.from_numpy(pi).to(device)  # (M,)
    return -(target * log_probs).sum()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # infer channels from encoder
    in_channels = int(board_to_tensor(chess.Board()).shape[0])

    net = DualHeadNet(in_channels=in_channels, hidden=128, move_emb=64).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4, weight_decay=1e-5)

    # self-play
    iters = 10
    games_per_iter = 10
    sims_per_move = 200
    c_puct = 1.5
    max_plies = 160
    temp_moves = 10

    # training
    epochs = 3
    batch_size = 32
    lambda_policy = 1.0

    for it in range(1, iters + 1):
        print(f"\n=== Iter {it}/{iters}: self-play ===")
        dataset = []
        for g in range(1, games_per_iter + 1):
            dataset.extend(generate_selfplay_game(
                net, device=device,
                sims_per_move=sims_per_move,
                c_puct=c_puct,
                max_plies=max_plies,
                temp_moves=temp_moves,
            ))
            if g % 5 == 0:
                print(f"  games {g}/{games_per_iter} | samples={len(dataset)}")

        print(f"=== Iter {it}: train on {len(dataset)} samples ===")
        random.shuffle(dataset)

        net.train()
        for ep in range(1, epochs + 1):
            total_v = 0.0
            total_p = 0.0
            steps = 0

            for start in range(0, len(dataset), batch_size):
                batch = dataset[start:start + batch_size]
                if not batch:
                    continue

                xb = np.stack([s["x"] for s in batch]).astype(np.float32)
                zb = np.array([s["z"] for s in batch], dtype=np.float32)

                x = torch.from_numpy(xb).to(device)
                z = torch.from_numpy(zb).to(device)

                state_emb, v = net(x)
                vloss = torch.nn.functional.mse_loss(v, z)

                ploss = 0.0
                for i, s in enumerate(batch):
                    se = state_emb[i:i+1]  # (1,H)
                    ploss = ploss + policy_loss_for_sample(net, se, s["moves_uci"], s["pi"], device=device)
                ploss = ploss / len(batch)

                loss = vloss + lambda_policy * ploss

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()

                total_v += float(vloss.item())
                total_p += float(ploss.item())
                steps += 1

            print(f"  Epoch {ep}/{epochs} | vMSE={total_v/steps:.4f} | pCE={total_p/steps:.4f}")

        os.makedirs("checkpoints", exist_ok=True)
        ckpt = f"checkpoints/dual_puct_iter{it}.pt"
        torch.save(net.state_dict(), ckpt)
        print(f"Saved: {ckpt}")

if __name__ == "__main__":
    main()