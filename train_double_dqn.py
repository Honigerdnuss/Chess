import torch
import torch.nn as nn 
import torch.optim as optim
import numpy as np
import random
import chess
from env_chess import ChessEnv
from state_representation import board_to_tensor
from action_encoding import encode_move, decode_move
from dqn_model import DQN
from replay_buffer import ReplayBuffer
from pgn_loader import load_games, extract_training_data_from_games

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUFFER_SIZE = 50000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-4
EPS_MAX = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.999
NUM_EPISODES = 2001
TARGET_UPDATE = 10

env = ChessEnv()
policy_net = DQN().to(device)
target_net = DQN().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
replay_buffer = ReplayBuffer(BUFFER_SIZE)

epsilon = EPS_MAX

def select_action(state_tensor, board, epsilon):
    legal_moves = list(board.legal_moves)
    legal_indices = [encode_move(m) for m in legal_moves]
    if len(legal_indices) == 0:
        return None
    state_tensor = torch.tensor(state_tensor, dtype = torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = policy_net(state_tensor)[0]
    
    if random.random() < epsilon:
        return np.random.choice(legal_indices)
    else:
        legal_q = q_values[legal_indices]
        best_action = torch.argmax(legal_q).item()
        return legal_indices[best_action]    
        
    


def train_step():
    if len(replay_buffer) < BATCH_SIZE:
        return
    
    states,actions,rewards,next_states,dones, next_fens = replay_buffer.sample(BATCH_SIZE)
    states = torch.tensor(states, dtype=torch.float32).to(device)
    next_states = torch.tensor(next_states, dtype=torch.float32).to(device)
    actions = torch.tensor(actions, dtype=torch.long).to(device)
    rewards = torch.tensor(rewards,dtype=torch.float32).to(device)
    dones = torch.tensor(dones, dtype=torch.float32).to(device)

    q_values = policy_net(states)
    q_values = q_values.gather(1,actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        #double dqn chnage
        next_policy_q = policy_net(next_states)
        next_target_q = target_net(next_states)
        #next_q_values = target_net(next_states)
        max_next_q_list = []
        for i in range(BATCH_SIZE):
            if dones[i] == 1:
                max_next_q_list.append(0.0)
                continue
            board = chess.Board(next_fens[i])
            legal_moves = list(board.legal_moves)
            if len(legal_moves) == 0:
                max_next_q_list.append(0.0)
                continue
            legal_indices = [encode_move(m) for m in legal_moves]
            legal_policy_q = next_policy_q[i][legal_indices]
            best_index = torch.argmax(legal_policy_q).item()
            best_action = legal_indices[best_index]
            best_q = next_target_q[i][best_action].item()
            max_next_q_list.append(best_q)
        max_next_q = torch.tensor(max_next_q_list,dtype=torch.float32).to(device)    
        target = rewards + GAMMA * max_next_q * (1 - dones)

    loss = nn.MSELoss()(q_values, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


print("Loading pretrain games")
games = load_games("games.pgn", max_games=200)
real_data = extract_training_data_from_games(games)

for state, action, reward, next_state, done, next_fen in real_data:
    replay_buffer.push(state, action, reward, next_state,done, next_fen)
for _ in range(500):
    train_step()



for episode in range(NUM_EPISODES):
    
     env.episode = episode
     board = env.reset()
     state = board_to_tensor(board)
     done = False
     total_reward = 0
     while not done:
        action_index = select_action(state, board, epsilon)
        if action_index is None:
            break

        move = decode_move(action_index)
        
        next_board, reward, done = env.step(move)
        next_state = board_to_tensor(next_board)
                    
        replay_buffer.push(state,action_index,reward,next_state,done, next_board.fen())
        # train_step()
        state = next_state
        board = next_board
        total_reward += reward

     for _ in range(20):
      train_step()
     epsilon = max(EPS_MIN, epsilon * EPS_DECAY)
     if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
        env.print_stats()
     print(f"episode number {episode} finished with total reward of {total_reward},epsilon is {epsilon:.2f} ")
     #print("Replay buffer size:", len(replay_buffer))

torch.save(policy_net.state_dict(),"trained_double_model.pt")