# pretrain_supervised.py
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import chess

from lichess_npz_dataset import LichessNPZDataset

# IMPORT YOUR MODEL HERE
# from your_model_file import ChessNet
from dual_net import DualHeadNet
from encode import board_to_tensor


# ============================================================
# ------------------ HYPERPARAMETERS -------------------------
# ============================================================

SHARD_DIR = "lichess_npz"
CHECKPOINT_DIR = "checkpoints"

EPOCHS = 3
BATCH_SIZE = 32
LR = 2e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

VAL_FRACTION = 0.02
NUM_WORKERS = 0

W_POLICY = 1.0
W_VALUE = 0.5

USE_AMP = True
MASK_ILLEGAL_MOVES = True   # Only works if dataset includes FEN
SAVE_EVERY_STEPS = 500      # Intra-epoch checkpoint cadence; set 0 to disable


# ============================================================
# -------------------- UTILITY FUNCTIONS ---------------------
# ============================================================

def seed_everything(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unpack_batch(batch):
    """
    Supports:
      (X, (y_from,y_to,y_promo), y_value)
      (X, (y_from,y_to,y_promo), y_value, fen)
    """
    if len(batch) == 3:
        X, (y_from, y_to, y_promo), y_value = batch
        fen = None
    else:
        X, (y_from, y_to, y_promo), y_value, fen = batch
    return X, y_from, y_to, y_promo, y_value, fen


def value_loss(pred, target):
    return nn.MSELoss()(pred.view(-1), target)


def accuracy(logits, y):
    return (torch.argmax(logits, dim=-1) == y).float().mean().item()


# ============================================================
# -------------------- LEGAL MOVE MASKING --------------------
# ============================================================

def apply_masks(logits_from, logits_to, logits_promo, fens):
    """
    Masks illegal moves using python-chess.
    Works only if FEN is stored in dataset.
    """
    device = logits_from.device
    NEG = torch.finfo(logits_from.dtype).min

    B = logits_from.shape[0]

    from_mask = torch.zeros((B, 64), dtype=torch.bool, device=device)
    to_mask   = torch.zeros((B, 64), dtype=torch.bool, device=device)
    promo_mask= torch.zeros((B, 5),  dtype=torch.bool, device=device)

    promo_map = {
        None: 0,
        chess.QUEEN: 1,
        chess.ROOK: 2,
        chess.BISHOP: 3,
        chess.KNIGHT: 4,
    }

    for i, fen in enumerate(fens):
        try:
            board = chess.Board(fen)
            legal = list(board.legal_moves)
        except:
            from_mask[i].fill_(True)
            to_mask[i].fill_(True)
            promo_mask[i].fill_(True)
            continue

        if not legal:
            from_mask[i].fill_(True)
            to_mask[i].fill_(True)
            promo_mask[i].fill_(True)
            continue

        for mv in legal:
            from_mask[i, mv.from_square] = True
            to_mask[i, mv.to_square] = True
            promo_mask[i, promo_map.get(mv.promotion, 0)] = True

    logits_from = logits_from.masked_fill(~from_mask, NEG)
    logits_to   = logits_to.masked_fill(~to_mask, NEG)
    logits_promo= logits_promo.masked_fill(~promo_mask, NEG)

    return logits_from, logits_to, logits_promo


# ============================================================
# -------------------------- TRAIN ---------------------------
# ============================================================

def train_one_epoch(model, loader, optimizer, device, scaler, epoch_idx, checkpoint_dir):
    model.train()
    ce = nn.CrossEntropyLoss()

    total_loss = 0
    total_lp = 0
    total_lv = 0
    total_af = 0
    total_at = 0
    total_ap = 0
    n = 0

    for step_idx, batch in enumerate(loader, start=1):
        X, y_from, y_to, y_promo, y_value, fen = unpack_batch(batch)

        X = X.to(device)
        y_from = y_from.to(device)
        y_to = y_to.to(device)
        y_promo = y_promo.to(device)
        y_value = y_value.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            state_emb, v = model(X)
            logits_from, logits_to, logits_promo = model.policy_component_logits(state_emb)

            if MASK_ILLEGAL_MOVES and fen is not None:
                logits_from, logits_to, logits_promo = apply_masks(
                    logits_from, logits_to, logits_promo, tuple(fen)
                )

            lp = (
                ce(logits_from, y_from)
                + ce(logits_to, y_to)
                + ce(logits_promo, y_promo)
            )

            lv = value_loss(v, y_value)

            loss = W_POLICY * lp + W_VALUE * lv

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        total_loss += loss.item()
        total_lp += lp.item()
        total_lv += lv.item()
        total_af += accuracy(logits_from, y_from)
        total_at += accuracy(logits_to, y_to)
        total_ap += accuracy(logits_promo, y_promo)
        n += 1

        if SAVE_EVERY_STEPS > 0 and (step_idx % SAVE_EVERY_STEPS == 0):
            step_ckpt = os.path.join(checkpoint_dir, f"pretrained_e{epoch_idx:02d}_s{step_idx:05d}.pt")
            torch.save(model.state_dict(), step_ckpt)
            print(f"  [ckpt] saved {step_ckpt}")

    return (
        total_loss / n,
        total_lp / n,
        total_lv / n,
        total_af / n,
        total_at / n,
        total_ap / n,
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss()

    total_loss = 0
    n = 0

    for batch in loader:
        X, y_from, y_to, y_promo, y_value, fen = unpack_batch(batch)

        X = X.to(device)
        y_from = y_from.to(device)
        y_to = y_to.to(device)
        y_promo = y_promo.to(device)
        y_value = y_value.to(device)

        state_emb, v = model(X)
        logits_from, logits_to, logits_promo = model.policy_component_logits(state_emb)

        lp = (
            ce(logits_from, y_from)
            + ce(logits_to, y_to)
            + ce(logits_promo, y_promo)
        )
        lv = value_loss(v, y_value)
        loss = W_POLICY * lp + W_VALUE * lv

        total_loss += loss.item()
        n += 1

    return total_loss / n


# ============================================================
# --------------------------- MAIN ---------------------------
# ============================================================

def main():
    seed_everything()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    dataset = LichessNPZDataset(SHARD_DIR)

    val_size = int(len(dataset) * VAL_FRACTION)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    in_channels = int(board_to_tensor(chess.Board()).shape[0])
    model = DualHeadNet(in_channels=in_channels, hidden=128, move_emb=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device == "cuda"))

    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_stats = train_one_epoch(
            model, train_loader, optimizer, device, scaler, epoch, CHECKPOINT_DIR
        )
        val_loss = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:02d} | "
            f"TrainLoss={train_stats[0]:.4f} "
            f"(Policy={train_stats[1]:.4f}, Value={train_stats[2]:.4f}) | "
            f"Acc(F/T/P)={train_stats[3]:.3f}/{train_stats[4]:.3f}/{train_stats[5]:.3f} | "
            f"ValLoss={val_loss:.4f} | "
            f"{time.time()-t0:.1f}s"
        )

        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "pretrained_last.pt"))

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "pretrained_best.pt"))

    print("Training complete.")


if __name__ == "__main__":
    main()
