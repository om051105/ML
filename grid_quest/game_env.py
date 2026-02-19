import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Grid cell types
EMPTY = 0
AGENT = 1
TREASURE = 2
TRAP = 3

GRID_SIZE = 8

class GridQuestEnv(gym.Env):
    """
    Custom 8x8 Grid Quest Environment for Reinforcement Learning.
    
    - Agent starts at top-left (0,0)
    - Must reach Treasure while avoiding Traps
    - Rewards: +10 treasure, -5 trap, -0.1 per step (time penalty)
    """
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.grid_size = GRID_SIZE
        self.render_mode = render_mode

        # 4 actions: 0=Up, 1=Down, 2=Left, 3=Right
        self.action_space = spaces.Discrete(4)

        # Observation: flattened grid (64 values, each 0-3)
        self.observation_space = spaces.Box(
            low=0, high=3,
            shape=(self.grid_size * self.grid_size,),
            dtype=np.float32
        )

        # Fixed trap positions
        self.trap_positions = [
            (1, 2), (2, 4), (3, 1), (4, 5),
            (5, 2), (6, 3), (7, 1), (3, 6),
            (5, 5), (1, 6), (6, 6), (4, 3)
        ]
        self.treasure_pos = (7, 7)
        self.agent_pos = (0, 0)
        self.steps = 0
        self.max_steps = 200

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = (0, 0)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        row, col = self.agent_pos
        if action == 0:   row = max(0, row - 1)        # Up
        elif action == 1: row = min(self.grid_size - 1, row + 1)  # Down
        elif action == 2: col = max(0, col - 1)        # Left
        elif action == 3: col = min(self.grid_size - 1, col + 1)  # Right

        self.agent_pos = (row, col)
        self.steps += 1

        reward = -0.1  # Time penalty per step
        terminated = False
        truncated = False

        if self.agent_pos == self.treasure_pos:
            reward = 10.0
            terminated = True
        elif self.agent_pos in self.trap_positions:
            reward = -5.0
            terminated = True

        if self.steps >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for (r, c) in self.trap_positions:
            grid[r][c] = TRAP
        gr, gc = self.treasure_pos
        grid[gr][gc] = TREASURE
        ar, ac = self.agent_pos
        grid[ar][ac] = AGENT
        return grid.flatten()

    def get_grid(self):
        """Returns the 2D grid for rendering."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        for (r, c) in self.trap_positions:
            grid[r][c] = TRAP
        gr, gc = self.treasure_pos
        grid[gr][gc] = TREASURE
        ar, ac = self.agent_pos
        grid[ar][ac] = AGENT
        return grid

    def render(self):
        pass
