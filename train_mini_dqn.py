import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np

from mini_env_chess import mini_env
from mini_state_representation import board_to_tensor
from mini_action_encoding import decode_move, get_legal_action_moves
from mini_dqn_model import minidqn
from replay_buffer import ReplayBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BUFFER_SIZE = 50000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-4
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.995
NUM_EPISODES = 2000
TARGET_UPDATE = 20

env = mini_env()
policy_net = minidqn().to(device)
target_net = minidqn.to(device)

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()
optimizer = optim.Adam(policy_net.parameters(), lr = LR)
replay_buffer = ReplayBuffer(BUFFER_SIZE)
epsilon = EPS_START

def select_action(state,tensor, board):
    legal_actions = get_legal_action_moves(board)
    if len(legal_actions) == 0:
        return None
    
    if random.random() < epsilon :
        return random.choice(legal_actions)
    state_tensor = torch.tensor(state.tensor, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = policy_net(state_tensor)[0]
    legal_q = q_values [legal_actions]
    best = torch.argmax(legal_q).item()
    return legal_actions[best]

def train_step():
    if len(replay_buffer) < BATCH_SIZE:
        return
    states, actions, rewards, next_states, dones, _ = replay_buffer.sample(BATCH_SIZE)
    states = torch.tensor(states, dtype=torch.float32).to(device)
    next_states = torch.tensor(next_states, dtype=torch.float32).to(device)
    actions = torch.tensor(actions).long().to(device)
    rewards = torch.tensor(rewards).float().to(device)
    dones = torch.tensor (dones).float().to(device)
    q_values = policy_net(states)
    q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q_values = target_net(next_states)
        max_next_q = next_q_values.max(1)[0]
        target = rewards + GAMMA *max_next_q * (1 - dones)
    loss = nn.MSELoss()(q_values, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
for episode in range(NUM_EPISODES):
    board = env.reset()
    state = board_to_tensor(board)
    done = False
    total_reward = 0
    while not done:
        action_index = select_action(state, board)
        if action_index is None:
            break
        move = decode_move(action_index)
        next_board, reward, done = env.step(move)
        next_state = board_to_tensor(next_board)
        replay_buffer.push(state, action_index, reward, next_state, done, None)
        train_step()
        state = next_state
        board = next_board
        total_reward += reward
    epsilon = max(EPS_END, epsilon*EPS_DECAY)
    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
        env.print_stats()
    print(f"Episode {episode} | Reward {total_reward:.2f} | Epsilon {epsilon:.2f}")
    torch.save(policy_net.state_dict(),"mini_trained_model.pt")
