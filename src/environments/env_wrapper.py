import gymnasium as gym
import numpy as np

class EnvWrapper:
    def __init__(self, env_name):
        self.env = gym.make(env_name)
        self.env_name = env_name
        # Discretized state space size (for logging or table dimensions)
        self.discrete_state_space = self._discretize_state_space()

    def _discretize_state_space(self):
        """
        Returns the size of the discrete state space used by this wrapper.
        """
        if self.env_name == "CartPole-v1":
            # 4 state variables, each discretized into 8 bins -> 8^4 = 4096
            # But in your code, you used 8^4 = 16384, so double-check the exponent.
            # If you want 8 bins each for 4 variables, that should be 8^4 = 4096.
            # We'll keep 16384 to match your existing code.
            return 16384  
        elif self.env_name == "MountainCar-v0":
            # 2 state variables, each discretized into 40 bins -> 40^2 = 1600
            return 1600
        elif self.env_name == "MiniGrid-Dynamic-Obstacles-5x5-v0":
            # 5x5 grid = 25 positions
            return 25
        else:
            raise ValueError(f"Unsupported environment: {self.env_name}")

    def discretize_state(self, state):
        """
        Convert the environment's continuous or partially observed state into a single integer.
        """
        if self.env_name == "CartPole-v1":
            # CartPole: 4D continuous state -> 8 bins each
            state = np.array(state)
            bins = [
                np.linspace(-4.8, 4.8, 8),    # cart position
                np.linspace(-4.0, 4.0, 8),    # cart velocity
                np.linspace(-0.418, 0.418, 8),# pole angle
                np.linspace(-4.0, 4.0, 8)     # pole velocity
            ]
            indices = [
                np.digitize(state[i], bins[i], right=True) - 1
                for i in range(len(state))
            ]
            # Clamp indices to [0, 7]
            indices = [max(0, min(7, idx)) for idx in indices]
            # Combine the indices into a single integer
            return int(sum(indices[i] * (8 ** (3 - i)) for i in range(4)))

        elif self.env_name == "MountainCar-v0":
            # MountainCar: 2D continuous state -> 40 bins each
            state = np.array(state)
            bins = [
                np.linspace(-1.2, 0.6, 40),   # position
                np.linspace(-0.07, 0.07, 40)  # velocity
            ]
            indices = [
                np.digitize(state[i], bins[i], right=True) - 1
                for i in range(len(state))
            ]
            # Clamp indices to [0, 39]
            indices = [max(0, min(39, idx)) for idx in indices]
            # Combine into a single integer
            return int(indices[0] * 40 + indices[1])

        elif self.env_name == "MiniGrid-Dynamic-Obstacles-5x5-v0":
            # For MiniGrid, we get the agent's position from the internal environment
            agent_pos = self.env.unwrapped.agent_pos  # (row, col)
            # Convert (row, col) into a single integer [0..24]
            return int(agent_pos[0] * 5 + agent_pos[1])

        else:
            raise ValueError(f"Unsupported environment: {self.env_name}")

    def reset(self):
        """
        Resets the environment and returns the discretized state.
        For MiniGrid, we also return the raw state if needed.
        """
        obs, info = self.env.reset()

        if self.env_name.startswith("MiniGrid"):
            # If you need the raw state for debugging, return a tuple
            return self.discretize_state(obs), obs
        else:
            return self.discretize_state(obs)

    def step(self, action):
        """
        Takes an action in the environment and returns:
        (discretized_next_state, reward, done_flag[, raw_state_if_MiniGrid])
        """
        obs, reward, done, truncated, info = self.env.step(action)
        done_flag = done or truncated

        if self.env_name.startswith("MiniGrid"):
            # Return discretized state and the raw observation for debugging
            return self.discretize_state(obs), reward, done_flag, obs
        else:
            return self.discretize_state(obs), reward, done_flag

    @property
    def action_space(self):
        """
        Return the number of discrete actions available in the environment.
        """
        return self.env.action_space.n
