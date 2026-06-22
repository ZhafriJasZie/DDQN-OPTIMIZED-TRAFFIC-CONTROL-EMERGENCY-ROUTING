import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

# 1. NEURAL NETWORK ARCHITECTURE
# Processes the state vector [Queue, Wait, Emergency] for 8 lanes
class DQNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size) # Outputs Q-values for 4 phases 

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# 2. DOUBLE DQN LOGIC
class DDQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000) # Experience Replay buffer
        self.gamma = 0.95    # Discount factor
        self.epsilon = 1.0   # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.95
        self.learning_rate = 0.001
        self.update_target_freq = 10 # Steps before syncing networks
        self.step_counter = 0

        # Double DQN requires two identical networks 
        self.model = DQNetwork(state_size, action_size)        # Primary Network
        self.target_model = DQNetwork(state_size, action_size) # Target Network
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.update_target_network()

    def update_target_network(self):
        """Syncs the Primary Network weights to the Target Network."""
        self.target_model.load_state_dict(self.model.state_dict())

    def remember(self, state, action, reward, next_state, done):
        """Stores transitions for training."""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        """Chooses an action using Epsilon-Greedy policy."""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            act_values = self.model(state)
        return torch.argmax(act_values).item()
    
    def decay_epsilon(self):
        """Decays exploration rate once per episode."""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def replay(self, batch_size):
        """Trains the agent using the Double DQN update rule (Vectorized)."""
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)
        
        # Vectorize components into tensors for high-performance batch updates
        states = torch.FloatTensor(np.array([t[0] for t in minibatch]))
        actions = torch.LongTensor([t[1] for t in minibatch]).unsqueeze(1)
        rewards = torch.FloatTensor([t[2] for t in minibatch]).unsqueeze(1)
        next_states = torch.FloatTensor(np.array([t[3] for t in minibatch]))
        dones = torch.FloatTensor([t[4] for t in minibatch]).unsqueeze(1)

        # Get current Q-values for actions taken
        current_q = self.model(states).gather(1, actions)

        with torch.no_grad():
            # Double DQN rule implementation:
            # 1. Primary Network picks the best actions for next_state
            next_actions = torch.argmax(self.model(next_states), dim=1).unsqueeze(1)
            # 2. Target Network provides the evaluation Q-value for those actions
            next_q = self.target_model(next_states).gather(1, next_actions)
            # Compute target values
            target_q = rewards + (self.gamma * next_q * (1 - dones))

        # Single batch-wide optimization step
        self.optimizer.zero_grad()
        loss = nn.MSELoss()(current_q, target_q)
        loss.backward()
        self.optimizer.step()

        # Sync target network periodically
        self.step_counter += 1
        if self.step_counter % self.update_target_freq == 0:
            self.update_target_network()