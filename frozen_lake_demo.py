"""
Reinforcement Learning Challenge: Frozen Lake
Train an agent (Q-learning) to navigate a frozen lake to reach a goal while avoiding holes.
Then WATCH the trained agent play with a visual render.
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time

# ----------------------------------------------------------------------
# 1. Create the environment (no rendering during training = fast)
# ----------------------------------------------------------------------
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

learning_rate = 0.1
discount_factor = 0.99

epsilon = 1.0
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.0005

rewards_per_episode = []

# ----------------------------------------------------------------------
# 4. Train the agent
# ----------------------------------------------------------------------
for episode in range(n_episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0

    for step in range(max_steps):
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state, :])

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        best_next_action = np.max(Q[next_state, :])
        Q[state, action] = Q[state, action] + learning_rate * (
            reward + discount_factor * best_next_action - Q[state, action]
        )

        state = next_state
        total_reward += reward

        if done:
            break

    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
    rewards_per_episode.append(total_reward)

print("Training finished.\n")
env.close()

# ----------------------------------------------------------------------
# 5. Evaluate the agent (no rendering, fast, statistical)
# ----------------------------------------------------------------------
eval_env = gym.make("FrozenLake-v1", is_slippery=True)
n_eval_episodes = 1000
success_count = 0
steps_list = []

for episode in range(n_eval_episodes):
    state, _ = eval_env.reset()
    done = False
    steps = 0

    for step in range(max_steps):
        action = np.argmax(Q[state, :])
        state, reward, terminated, truncated, _ = eval_env.step(action)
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
eval_env.close()

# ----------------------------------------------------------------------
# 6. Learning curve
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
# 7. Learned policy as a grid of arrows
# ----------------------------------------------------------------------
action_arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
grid_size = int(np.sqrt(n_states))

desc_env = gym.make("FrozenLake-v1")
desc = desc_env.unwrapped.desc.astype(str)
desc_env.close()

print("\nLearned policy (H = hole, G = goal):")
for r in range(grid_size):
    row = []
    for c in range(grid_size):
        s = r * grid_size + c
        tile = desc[r][c]
        row.append(tile if tile in ("H", "G") else action_arrows[np.argmax(Q[s, :])])
    print(" ".join(row))

# ----------------------------------------------------------------------
# 8. WATCH the trained agent play (visual window, needs `pygame`)
# ----------------------------------------------------------------------
print("\nLaunching visual demo... a window should open.")

n_demo_episodes = 5
demo_env = gym.make("FrozenLake-v1", is_slippery=True, render_mode="human")

for ep in range(n_demo_episodes):
    state, _ = demo_env.reset()
    done = False
    print(f"\n--- Demo episode {ep + 1} ---")

    for step in range(max_steps):
        demo_env.render()
        time.sleep(0.4)  # slow down so you can actually see each move

        action = np.argmax(Q[state, :])  # greedy = best learned action
        state, reward, terminated, truncated, _ = demo_env.step(action)
        done = terminated or truncated

        if done:
            demo_env.render()
            time.sleep(0.6)
            if reward == 1:
                print(f"Reached the goal in {step + 1} steps! 🎉")
            else:
                print(f"Fell in a hole after {step + 1} steps. ❄️")
            break

demo_env.close()
print("\nDemo finished.")
