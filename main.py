from collections import defaultdict
import gymnasium as gym
import numpy as np
from logic import CartPoolAgent
import matplotlib.pyplot as plt
from tqdm import tqdm   

env = gym.make("CartPole-v1")

k = 0.007
l = 0.05
epsilon_steps = 350
discount_rate = 1
step_size_initial = 0.45
step_size_final = 0.15
epsilon_final = 0.008
epsilon_initial = 0.9
step_size_decay = 0.005
num_of_bins = (10,8,10,8)
episode_length = 500
upper_bounds = (2.4, 6, 0.2095, 6)
lower_bounds = (-2.4, -6, -0.2095, -6)
episode_decay = 0.01

env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=episode_length)

agent = CartPoolAgent(
    env=env,
    k = k,
    l = l,
    step_size_initial=step_size_initial,
    step_size_steps = (step_size_initial-step_size_final)/step_size_decay,
    step_size_final = step_size_final,
    epsilon_steps = epsilon_steps,
    discount_rate=discount_rate,
    step_size=step_size_initial,
    epsilon_final=epsilon_final,
    epsilon_decay=(epsilon_initial-epsilon_final)/(episode_length-epsilon_steps),
    epsilon_initial=epsilon_initial,
    step_size_decay=step_size_decay,
    num_of_bins=num_of_bins,
    episode_length=episode_length,
    episode_decay=episode_decay,
    upper_bounds=upper_bounds,
    lower_bounds=lower_bounds
)

print(agent.step_size_steps)

for episode in tqdm(range(agent.episode_length)):
    obs, info = agent.env.reset()
    done = False
    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = agent.env.step(action)
        agent.update(obs, action, reward, terminated, next_obs)
        done = terminated or truncated
        obs = next_obs

    if(episode > 200):
        agent.decay_epsilon_inverse(episode)
      #agent.decay_epsilon_less_aggressive()

    #if (episode > agent.episode_length - agent.epsilon_steps):
    #    agent.decay_epsilon()

    #if (episode > agent.episode_length - agent.step_size_steps):
    #    agent.decay_step_size()
    agent.decay_step_size_inverse(episode)

# --- 1. View Training Stats ---
# RecordEpisodeStatistics stores data in return_queue
if hasattr(env, 'return_queue'):
    plt.figure(figsize=(10, 5))
    plt.plot(list(env.return_queue))
    plt.title("Agent Performance Over Time")
    plt.xlabel("Episode")
    plt.ylabel("Reward (Steps Survived)")
    plt.show()

# --- 2. View Finished Product Animation ---
print("\n--- Watching Trained Agent ---")
# Create a new env with rendering enabled
eval_env = gym.make("CartPole-v1", render_mode="human")
agent.epsilon = 0  # Turn off exploration for the demo

for i in range(0):  # Watch 5 games
    obs, info = eval_env.reset()
    done = False
    total_reward = 0
    
    while not done:
        action = agent.get_action(obs)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        total_reward += reward
        
    print(f"Demo Episode {i+1} Score: {total_reward}")

eval_env.close()