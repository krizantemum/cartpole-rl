from collections import defaultdict
import gymnasium as gym
import numpy as np

class CartPoolAgent:
    def __init__(
        self,
        env: gym.Env,
        discount_rate,
        step_size,
        epsilon_final,
        epsilon_decay,
        epsilon_initial,
        step_size_decay,
        num_of_bins,
        episode_length,
        episode_decay,
        upper_bounds,
        lower_bounds,
        epsilon_steps,
        step_size_final,
        step_size_steps,
        k,
        l,
        step_size_initial,

    ):
        self.step_size_initial = step_size_initial
        self.k = k
        self.l = l
        self.step_size_steps = step_size_steps
        self.step_size_final = step_size_final
        self.epsilon_steps = epsilon_steps
        self.episode_length = episode_length
        self.episode_decay = episode_decay
        self.step_size_decay = step_size_decay
        self.epsilon_decay = epsilon_decay
        self.epsilon_final = epsilon_final
        self.step_size = step_size
        self.discount_rate = discount_rate
        self.bins = [None] * 4
        self.upper_bounds = upper_bounds
        self.lower_bounds = lower_bounds
        self.num_of_bins = num_of_bins
        self.epsilon_initial = epsilon_initial

        print(self.num_of_bins)

        self.bins[0] = np.linspace(self.lower_bounds[0], self.upper_bounds[0], self.num_of_bins[0]-1)
        self.bins[1] = np.linspace(self.lower_bounds[1], self.upper_bounds[1], self.num_of_bins[1]-1)
        self.bins[2] = np.linspace(self.lower_bounds[2], self.upper_bounds[2], self.num_of_bins[2]-1)
        self.bins[3] = np.linspace(self.lower_bounds[3], self.upper_bounds[3], self.num_of_bins[3]-1)

        self.epsilon = epsilon_initial
        self.action_count = env.action_space.n
        self.env = env
        self.q_matrix = np.random.uniform(low=0, high=0, size = (num_of_bins[0], num_of_bins[1], num_of_bins[2], num_of_bins[3], self.action_count))

    def get_action(self, obs) -> int:
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        else:
            action_values = self.obs_to_bin(obs)
            return int(np.argmax(self.q_matrix[action_values]))
        
    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        terminated: bool,
        next_obs: np.ndarray,
    ):
        next_obs_val = self.obs_to_bin(next_obs)
        obs_val = self.obs_to_bin(obs)

        future_q_value = (not terminated) * np.max(self.q_matrix[next_obs_val])
        target = reward + self.discount_rate * future_q_value
        temporal_difference = target - self.q_matrix[obs_val][action]
        self.q_matrix[obs_val][action] = self.q_matrix[obs_val][action] + self.step_size * temporal_difference

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_final, self.epsilon - self.epsilon_decay)

    def decay_epsilon_less_aggressive(self):
        self.epsilon = max(self.epsilon_final, self.epsilon * 0.99)

    def decay_epsilon_inverse(self, episode):
        self.epsilon = self.epsilon_initial/(1+(self.l*episode))

    def decay_step_size(self):
        self.step_size = max(self.step_size_final, self.step_size - self.step_size_decay)
    
    def decay_step_size_inverse(self, episode):
        self.step_size = self.step_size_initial/(1+(self.k*episode))
    
    def obs_to_bin(self, obs) -> tuple:
        index0 = np.clip(np.digitize(obs[0],self.bins[0]), 0, self.num_of_bins[0] - 1)    
        index1 = np.clip(np.digitize(obs[1],self.bins[1]), 0, self.num_of_bins[1] - 1)
        index2 = np.clip(np.digitize(obs[2],self.bins[2]), 0, self.num_of_bins[2] - 1)
        index3 = np.clip(np.digitize(obs[3],self.bins[3]), 0, self.num_of_bins[3] - 1)
        return (index0, index1, index2, index3)





