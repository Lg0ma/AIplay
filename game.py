"""Pygame environment for the Snake game used by the RL agent.

- Provides the SnakeGameAI class for interaction.
- Renders game state and handles collisions and rewards.
- Supports multiple fruits (3) placed randomly on the grid.
"""
import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

pygame.init()
# Use a bundled TTF for consistent rendering; falls back to system font if changed
font = pygame.font.Font('arial.ttf', 25)
# font = pygame.font.SysFont('arial', 25)

# Reset function: AI can reset to start a new run
# Reward function: returned from play_step based on events (eat, collide)
# play_step: single environment step given an action
# is_collision: boundary/self collision detection

class Direction(Enum):
    """Discrete movement directions for the snake."""
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4
    
# Immutable 2D point for snake segments and fruit positions
Point = namedtuple('Point', 'x, y')

# rgb colors
WHITE = (255, 255, 255)
RED = (200,0,0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
BLACK = (0,0,0)

# Grid cell size in pixels
BLOCK_SIZE = 20
# Target frames per second (higher -> faster game)
SPEED = 60

class SnakeGameAI:
    """Snake game environment supporting AI actions.

    State:
    - display: pygame surface
    - snake: list[Point] (head at index 0)
    - direction: current Direction
    - food: list[Point] of 3 fruits
    - score: current score (fruits eaten)
    - frame_iter: frames since last reset (for stall penalty)
    """
    
    def __init__(self, w=1000, h=1000):
        """Initialize the game window and reset the environment."""
        self.w = w
        self.h = h
        # init display
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Snake')
        self.clock = pygame.time.Clock()
        self.reset()
        
        
    def reset(self):
        """Reset snake position, direction, score, fruit, and frame counter."""
        self.direction = Direction.RIGHT
        
        self.head = Point(self.w/2, self.h/2)
        self.snake = [self.head, 
                      Point(self.head.x-BLOCK_SIZE, self.head.y),
                      Point(self.head.x-(2*BLOCK_SIZE), self.head.y)]
        
        self.score = 0
        # Store multiple fruits as a list of Points
        self.food = []
        self._place_food()
        self.frame_iter = 0
        
    def _place_food(self):
        """Place exactly 3 fruits at random empty grid cells (not on the snake)."""
        self.food = []
        for _ in range(3):
            while True:
                x = random.randint(0, (self.w-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE 
                y = random.randint(0, (self.h-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE
                new_food = Point(x, y)
                # Avoid spawning on snake or overlapping fruits
                if new_food not in self.snake and new_food not in self.food:
                    self.food.append(new_food)
                    break

    def play_step(self, action):
        """Advance the game by one step given an action.
        Action: one-hot [straight, right, left].
        Returns: (reward, game_over, score)
        """
        self.frame_iter += 1
        # 1. collect user input (allows closing the window)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        # 2. move
        self._move(action) # update the head
        self.snake.insert(0, self.head)
        
        # 3. check if game over
        reward = 0
        game_over = False
        # End if collision or too many frames without progress
        if self.is_collision() or self.frame_iter >= 100*len(self.snake):
            game_over = True
            reward = -10  # negative reward for collision
            return reward, game_over, self.score

        # 4. place new food or just move
        food_eaten = None
        for food in self.food:
            if self.head == food:
                food_eaten = food
                break
                
        if food_eaten:
            self.score += 1
            reward = 10
            self.food.remove(food_eaten)
            # Place a new food to maintain 3 foods on screen
            while True:
                x = random.randint(0, (self.w-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE 
                y = random.randint(0, (self.h-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE
                new_food = Point(x, y)
                if new_food not in self.snake and new_food not in self.food:
                    self.food.append(new_food)
                    break
        else:
            # Normal advance: remove tail segment
            self.snake.pop()
        
        # 5. update ui and clock
        self._update_ui()
        self.clock.tick(SPEED)
        # 6. return game over and score
        return reward, game_over, self.score
    
    def is_collision(self, pt = None):
        """Check whether a point collides with walls or the snake body."""
        if pt is None:
            pt = self.head
        # hits boundary
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        # hits itself
        if pt in self.snake[1:]:
            return True
        
        return False
        
    def _update_ui(self):
        """Render the snake, fruits, and HUD to the display surface."""
        self.display.fill(BLACK)
        
        for pt in self.snake:
            pygame.draw.rect(self.display, BLUE1, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, BLUE2, pygame.Rect(pt.x+4, pt.y+4, 12, 12))
            
        for food in self.food:
            pygame.draw.rect(self.display, RED, pygame.Rect(food.x, food.y, BLOCK_SIZE, BLOCK_SIZE))
        
        text = font.render("Score: " + str(self.score), True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()
        
    # Action [1,0,0] straight, [0,1,0] right, [0,0,1] left
    def _move(self, action):
        """Update the snake head position based on the action and current direction."""
        # action = [straight, right, left]
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clockwise.index(self.direction)
        
        if np.array_equal(action, [1, 0, 0]):
            new_direction = clockwise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_direction = clockwise[next_idx]
        else:
            next_idx = (idx - 1) % 4
            new_direction = clockwise[next_idx]
            
        self.direction = new_direction
        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
            
        self.head = Point(x, y)
