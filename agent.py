# Reinforcement learning agent logic for Snake using a simple DQN setup.
# Contains the Agent class, training loop, and epsilon-greedy action selection.
import torch
import random
import numpy as np
from game import SnakeGameAI, Direction, Point
from collections import deque
from model import Linear_QNet, QTrainer
from helper import plot

# Experience replay capacity
MAX_MEMORY = 100_000
# Mini-batch size sampled from replay memory
BATCH_SIZE = 1000
# Learning rate for optimizer
LR = 0.001

class Agent:
    """Deep Q-Learning agent controlling the Snake.

    - Uses experience replay and a simple 2-layer MLP (Linear_QNet).
    - Epsilon-greedy policy to balance exploration/exploitation.
    - Trains with temporal-difference targets in QTrainer.
    """
    
    def __init__(self):
        """Initialize agent state, memory buffer, model, and trainer.
        Attempts to load the 100th checkpoint, then a default saved model.
        """
        self.n_games = 0
        # Epsilon controls exploration (higher -> more random moves)
        self.epsilon = 0
        # Discount factor for future rewards (0..1)
        self.gamma = 0.9
        # Ring buffer of past transitions (state, action, reward, next_state, done)
        self.memory = deque(maxlen=MAX_MEMORY)
        # Network: 11 inputs (state features), 256 hidden, 3 outputs (actions)
        self.model = Linear_QNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        
        # Try to load the 100th checkpoint model
        if self.model.load('model_checkpoint_200.pth'):
            print("Loaded checkpoint model from game 200")
        elif self.model.load():
            print("Loaded existing model from file")
        else:
            print("Starting with new model")

    def get_state(self,game):
        """Compute 11D state vector from current game observation.
        Encodes immediate danger, current direction, and closest food location.
        Returns a numpy int array of 0/1 values.
        """
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or
            (dir_l and game.is_collision(point_l)) or
            (dir_u and game.is_collision(point_u)) or
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or
            (dir_d and game.is_collision(point_l)) or
            (dir_l and game.is_collision(point_u)) or
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or
            (dir_u and game.is_collision(point_l)) or
            (dir_r and game.is_collision(point_u)) or
            (dir_l and game.is_collision(point_d)),
            
            dir_l,
            dir_r,
            dir_u,
            dir_d,
        ]
        
        # Use Manhattan distance to find closest fruit among potentially many
        if game.food:
            closest_food = min(game.food, key=lambda food: abs(food.x - game.head.x) + abs(food.y - game.head.y))
            state.extend([
                closest_food.x < game.head.x,  # Food is left
                closest_food.x > game.head.x,  # Food is right
                closest_food.y < game.head.y,  # Food is up
                closest_food.y > game.head.y,  # Food is down
            ])
        else:
            # No food available (should not happen normally)
            state.extend([False, False, False, False])
        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        """Store a transition in replay memory."""
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Train on a mini-batch sampled from replay memory (experience replay)."""
        if len(self.memory) > BATCH_SIZE:
            mini_batch = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_batch = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_batch)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        """Train on a single recent step (helpful for faster feedback)."""
        self.trainer.train_step(state, action, reward, next_state, done)
        
    def get_action(self, state):
        """Epsilon-greedy policy: random with probability epsilon, else argmax Q."""
        # Decrease exploration over time as number of games increases
        self.epsilon = 80 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
        return final_move
    
    
def train():
    """Main training loop: interacts with the game, trains the agent, and plots stats."""
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGameAI()
    while True:
        # get old state
        state_old = agent.get_state(game)
        # get move
        final_move = agent.get_action(state_old)
        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)
        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()
                print(f"New record! Model saved with score: {record}")

            print('Game', agent.n_games, 'Score', score, 'Record:', record)
            
            # Periodic checkpointing for safety/experimentation
            if agent.n_games % 100 == 0:
                agent.model.save(f'model_checkpoint_{agent.n_games}.pth')
                print(f"Checkpoint saved at game {agent.n_games}")
            
            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)
            

if __name__ == "__main__":
    train()