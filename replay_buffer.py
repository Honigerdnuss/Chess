import random
from collections import deque
import numpy as np


class ReplayBuffer:
    def __init__(self,capacity):
        self.buffer = deque(maxlen = capacity)

    def push(self, state, action, reward, next_state, done, next_fen):
        self.buffer.append((state, action, reward, next_state, done, next_fen))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, next_fen = zip(*batch)
        return(
            np.stack(state),
            np.array(action),
            np.array(reward,dtype=np.float32),
            np.stack(next_state),
            np.array(done, dtype=np.float32),
            next_fen
        )
    
    def __len__(self):
        return len(self.buffer)
    