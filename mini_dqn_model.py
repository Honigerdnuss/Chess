import torch
import torch.nn as nn
ACTION_SPACE = 625

class minidqn(nn.Module):
    def __init__(self):
        super(minidqn, self).__init__()
        self.network == nn.Sequential(
            nn.Conv2d(12, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 5 * 5, 256),
            nn.ReLU(),
            nn.Linear(256, ACTION_SPACE)
            
        )
        def forward(self, x):
            return self.network(x)
        