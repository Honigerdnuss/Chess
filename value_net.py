# value_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from encode import CHANNELS

class TinyValueNet(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.c1 = nn.Conv2d(CHANNELS, channels, 3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.c3 = nn.Conv2d(channels, channels, 3, padding=1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),   # output in [-1,1]
        )

    def forward(self, x):
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        v = self.head(x).squeeze(-1)
        return v