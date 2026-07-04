"""
Reinforcement Learning Challenge: Frozen Lake
Train an agent (Q-learning) to navigate a frozen lake to reach a goal while avoiding holes.
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. Create the environment
# ----------------------------------------------------------------------
# is_slippery=True -> stochastic transitions (classic "slippery" FrozenLake)
# is_slippery=False -> deterministic transitions (easier to learn, good for testing)
env = gym.make("FrozenLake-v1", is_slippery=True)

n_states = env.observation_space.n
n_actions = env.action_space.n

# ----------------------------------------------------------------------
# 2. Initialize the Q-table
# ----------------------------------------------------------------------
Q = np.zeros((n_states, n_actions))

# ----------------------------------------------------------------------
# 3. Hyperparameters
# ----------------------------------------------------------------------
n_episodes = 20000
max_steps = 100

learning_rate = 0.1       # alpha
discount_factor = 0.99    # gamma

epsilon = 1.0              # initial exploration rate
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.0005        # epsilon decays over episodes

rewards_per_episode = []

# ----------------------------------------------------------------------
# 4. Train the agent (epsilon-greedy Q-learning)
# ----------------------------------------------------------------------
for episode in range(n_episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0

    for step in range(max_steps):
        # Epsilon-greedy action selection
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()          # explore
        else:
            action = np.argmax(Q[state, :])              # exploit

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Q-learning update rule
        best_next_action = np.max(Q[next_state, :])
        Q[state, action] = Q[state, action] + learning_rate * (
            reward + discount_factor * best_next_action - Q[state, action]
        )

        state = next_state
        total_reward += reward

        if done:
            break

    # Decay epsilon (less exploration as training progresses)
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
    rewards_per_episode.append(total_reward)

print("Training finished.\n")

# ----------------------------------------------------------------------
# 5. Evaluate the agent (no exploration, pure exploitation)
# ----------------------------------------------------------------------
n_eval_episodes = 1000
success_count = 0
steps_list = []

for episode in range(n_eval_episodes):
    state, _ = env.reset()
    done = False
    steps = 0

    for step in range(max_steps):
        action = np.argmax(Q[state, :])
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1
        if done:
            if reward == 1:
                success_count += 1
            break

    steps_list.append(steps)

success_rate = success_count / n_eval_episodes
avg_steps = np.mean(steps_list)

print(f"Evaluation over {n_eval_episodes} episodes:")
print(f"  Success rate      : {success_rate * 100:.2f}%")
print(f"  Average steps     : {avg_steps:.2f}")

# ----------------------------------------------------------------------
# 6. Visualize learning progress
# ----------------------------------------------------------------------
window = 500
moving_avg = np.convolve(rewards_per_episode, np.ones(window) / window, mode="valid")

plt.figure(figsize=(10, 5))
plt.plot(moving_avg)
plt.title(f"Q-Learning on FrozenLake — {window}-episode moving average reward")
plt.xlabel("Episode")
plt.ylabel("Average reward (success rate)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=120)
print("\nLearning curve saved to learning_curve.png")

# ----------------------------------------------------------------------
# 7. Show the learned policy as arrows on the grid
# ----------------------------------------------------------------------
action_arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
grid_size = int(np.sqrt(n_states))
policy_grid = []

desc = env.unwrapped.desc.astype(str)

for r in range(grid_size):
    row = []
    for c in range(grid_size):
        s = r * grid_size + c
        tile = desc[r][c]
        if tile in ("H", "G"):
            row.append(tile)
        else:
            row.append(action_arrows[np.argmax(Q[s, :])])
    policy_grid.append(row)

print("\nLearned policy (H = hole, G = goal):")
for row in policy_grid:
    print(" ".join(row))

env.close()
