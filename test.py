import numpy as np
import pyvinecopulib as pv
import torch
import rbp
import matplotlib.pyplot as plt
import gymnasium as gym

from order_test import conditional_vine_copula
from scipy.stats import norm
from scipy.stats import gaussian_kde
from scipy.special import ndtr

# env = gym.make('CartPole-v1', render_mode="human")
env = gym.make("MountainCarContinuous-v0", render_mode="human", goal_velocity=0.1)  
# Reset environment to start a new episode
observation, info = env.reset(seed=123, options={"low": -0.7, "high": -0.5}) 
# observation: what the agent can "see" - cart position, velocity
# info: extra debugging information (usually not needed for basic learning)

print(f"Starting observation: {observation}")

n = 1000 #truncation limit
obs_d = env.observation_space.shape[0]
act_d = env.action_space.shape[0]
episode_over = False
total_reward = 0

observations = np.zeros((n, obs_d))
actions = np.zeros((n, act_d))

i=0
while not episode_over:
    # Choose an action: 0 = push cart left, 1 = push cart right
    actions[i] = env.action_space.sample()  # Random action for now - real agents will be smarter!

    # Take the action and see what happens
    observations[i], reward, terminated, truncated, info = env.step(actions[i])

    total_reward += reward
    episode_over = terminated or truncated
    i+=1
print(i)
print(f"Episode finished! Total reward: {total_reward}")
env.close()
