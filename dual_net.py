# dual_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from move_encoding import NUM_PROMO

class DualHeadNet(nn.Module):
    """
    Input: board tensor (B, C, 8, 8)
    Outputs:
      - value: (B,) in [-1, 1]
      - policy_logits_for_moves(state_emb, move_features): (B, M) logits over legal moves
    """

    def __init__(self, in_channels: int, hidden: int = 128, move_emb: int = 64):
        super().__init__()

        # --- trunk (tiny CNN) ---
        self.conv1 = nn.Conv2d(in_channels, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden, hidden, 3, padding=1)

        self.bn1 = nn.BatchNorm2d(hidden)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.bn3 = nn.BatchNorm2d(hidden)

        # global pooling -> state embedding
        self.state_fc = nn.Linear(hidden, hidden)

        # --- value head ---
        self.value_fc1 = nn.Linear(hidden, hidden)
        self.value_fc2 = nn.Linear(hidden, 1)

        # --- supervised component policy heads ---
        # Used by pretrain_supervised.py (predict from/to/promo independently)
        self.policy_from_fc = nn.Linear(hidden, 64)
        self.policy_to_fc = nn.Linear(hidden, 64)
        self.policy_promo_fc = nn.Linear(hidden, NUM_PROMO)

        # --- move embeddings (policy head) ---
        self.from_emb = nn.Embedding(64, move_emb)
        self.to_emb   = nn.Embedding(64, move_emb)
        self.pro_emb  = nn.Embedding(NUM_PROMO, move_emb)

        # project move embedding -> hidden
        self.move_fc = nn.Linear(3 * move_emb, hidden)

        # project state embedding -> hidden (for dot product scoring)
        self.state_policy_fc = nn.Linear(hidden, hidden)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 8, 8)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        # global average pooling over 8x8
        x = x.mean(dim=(2, 3))  # (B, hidden)
        x = F.relu(self.state_fc(x))  # (B, hidden)
        return x

    def value(self, state_emb: torch.Tensor) -> torch.Tensor:
        v = F.relu(self.value_fc1(state_emb))
        v = torch.tanh(self.value_fc2(v)).squeeze(-1)  # (B,)
        return v

    def policy_component_logits(self, state_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns independent component logits for supervised pretraining:
          - from logits:  (B, 64)
          - to logits:    (B, 64)
          - promo logits: (B, NUM_PROMO)
        """
        logits_from = self.policy_from_fc(state_emb)
        logits_to = self.policy_to_fc(state_emb)
        logits_promo = self.policy_promo_fc(state_emb)
        return logits_from, logits_to, logits_promo

    def policy_logits(self, state_emb: torch.Tensor, from_sq, to_sq, promo) -> torch.Tensor:
        """
        state_emb: (B, hidden)
        from_sq,to_sq,promo: (B, M) int tensors (batch with same M) OR (M,) for single state (B=1).
        Returns: (B, M) logits
        """
        # Embed moves
        fe = self.from_emb(from_sq)
        te = self.to_emb(to_sq)
        pe = self.pro_emb(promo)
        me = torch.cat([fe, te, pe], dim=-1)  # (..., 3*move_emb)

        me = F.relu(self.move_fc(me))  # (..., hidden)

        se = F.relu(self.state_policy_fc(state_emb))  # (B, hidden)

        # Dot product: score each move by alignment with state
        # If inputs are (M, hidden) and state is (1, hidden), broadcasting works.
        logits = (me * se.unsqueeze(-2)).sum(dim=-1)  # (B, M)
        return logits

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state_emb = self.trunk(x)
        v = self.value(state_emb)
        return state_emb, v
