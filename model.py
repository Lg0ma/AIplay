"""Neural network model and trainer for DQN used by the Snake agent.

- Linear_QNet: simple 2-layer MLP mapping state -> Q-values for actions.
- QTrainer: performs a single TD update step for batches or single samples.
"""
import torch 
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os 


class Linear_QNet(nn.Module):
    """Simple feed-forward network with one hidden layer for Q-value prediction."""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """Compute forward pass; returns Q-values for each action."""
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x
    
    def save(self, file_name='model.pth'):
        """Save network weights to ./model/<file_name>."""
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
            
        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)
    
    def load(self, file_name='model.pth'):
        """Load network weights from ./model/<file_name>; returns True if found."""
        model_folder_path = './model'
        file_name = os.path.join(model_folder_path, file_name)
        if os.path.exists(file_name):
            self.load_state_dict(torch.load(file_name))
            self.eval()  # Set to evaluation mode for inference
            return True
        return False
        
class QTrainer:
    """Handles training steps for the DQN using MSE loss and Adam optimizer."""
    def __init__(self, model, lr, gamma):
        self.model = model
        self.lr = lr
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        """Perform a single training step.
        Supports both single samples and batches.
        state: shape (N, state_dim) or (state_dim)
        action: shape (N, action_dim one-hot) or (action_dim one-hot)
        reward: shape (N,) or ()
        next_state: shape like state
        done: iterable of booleans or single boolean
        """
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float)
        #(n, x)

        if len(state.shape) == 1:
            # (1, x) - ensure batch dimension exists for single sample
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )  # Convert single boolean to tuple
            
        # predicted Q values with current state
        pred = self.model(state)

        # Build target Q values equal to pred except for taken action indices
        target = pred.clone()
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Bellman target: r + gamma * max_a' Q(next_state, a')
                Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))

            # action is one-hot: pick index of the taken action for this sample
            target[idx][torch.argmax(action[idx]).item()] = Q_new

        # Train the model
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()
        self.optimizer.step()