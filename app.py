"""DQN CartPole training dashboard — Haikali Haikali, NUST coursework.

Portfolio transcription of the documented original implementation.
"""
from collections import deque, namedtuple
from pathlib import Path
import random

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim

Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))
CHECKPOINT = Path("best_dashboard_cartpole_dqn.pth")


class SmartReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done):
        self.memory.append(Transition(state, action, reward, next_state, done))

    def sample_batch(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class CartPoleDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_size, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, state):
        return self.model(state)


def choose_action(state, policy_network, epsilon, action_size, device):
    if random.random() < epsilon:
        return random.randrange(action_size)
    state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        q_values = policy_network(state_tensor)
    return q_values.argmax().item()


def train_dqn(policy_network, target_network, memory, optimizer,
              loss_function, batch_size, gamma, device):
    if len(memory) < batch_size:
        return None
    batch = Transition(*zip(*memory.sample_batch(batch_size)))
    states = torch.as_tensor(np.array(batch.state), dtype=torch.float32, device=device)
    actions = torch.as_tensor(batch.action, dtype=torch.long, device=device).unsqueeze(1)
    rewards = torch.as_tensor(batch.reward, dtype=torch.float32, device=device).unsqueeze(1)
    next_states = torch.as_tensor(np.array(batch.next_state), dtype=torch.float32, device=device)
    dones = torch.as_tensor(batch.done, dtype=torch.float32, device=device).unsqueeze(1)
    current_q_values = policy_network(states).gather(1, actions)
    with torch.no_grad():
        next_q_values = target_network(next_states).max(1)[0].unsqueeze(1)
        target_q_values = rewards + gamma * next_q_values * (1 - dones)
    loss = loss_function(current_q_values, target_q_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def plot_rewards(episode_rewards, moving_average_rewards):
    fig, ax = plt.subplots(figsize=(10, 5))
    episodes = np.arange(1, len(episode_rewards) + 1)
    ax.plot(episodes, episode_rewards, label="Episode reward", alpha=0.65)
    ax.plot(episodes, moving_average_rewards, label="20-episode moving average")
    ax.set(xlabel="Episode", ylabel="Reward", title="DQN CartPole training progress")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def run_training(number_of_episodes, learning_rate, gamma, epsilon_decay, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    policy_network = CartPoleDQN(state_size, action_size).to(device)
    target_network = CartPoleDQN(state_size, action_size).to(device)
    target_network.load_state_dict(policy_network.state_dict())
    target_network.eval()
    memory = SmartReplayMemory(capacity=10_000)
    optimizer = optim.Adam(policy_network.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    batch_size = 64
    minimum_epsilon, epsilon = 0.05, 1.0
    target_update_frequency = 10
    episode_rewards, moving_average_rewards = [], []
    best_reward = -float("inf")
    threshold_episode = None

    progress_bar = st.progress(0.0)
    metrics_placeholder = st.empty()
    chart_placeholder = st.empty()
    status_placeholder = st.empty()
    try:
        for episode in range(number_of_episodes):
            state, _ = env.reset(seed=seed if episode == 0 else None)
            total_reward, done = 0.0, False
            while not done:
                action = choose_action(state, policy_network, epsilon, action_size, device)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                # Bootstrap at a time-limit truncation; stop only on actual termination.
                memory.store(state, action, reward, next_state, terminated)
                train_dqn(policy_network, target_network, memory, optimizer,
                          loss_function, batch_size, gamma, device)
                state = next_state
                total_reward += reward

            epsilon = max(minimum_epsilon, epsilon * epsilon_decay)
            if (episode + 1) % target_update_frequency == 0:
                target_network.load_state_dict(policy_network.state_dict())

            episode_rewards.append(total_reward)
            moving_average = float(np.mean(episode_rewards[-20:]))
            moving_average_rewards.append(moving_average)
            if total_reward > best_reward:
                best_reward = total_reward
                torch.save(policy_network.state_dict(), CHECKPOINT)

            progress_bar.progress((episode + 1) / number_of_episodes)
            with metrics_placeholder.container():
                a, b, c, d = st.columns(4)
                a.metric("Episode", episode + 1)
                b.metric("Current reward", int(total_reward))
                c.metric("Best training reward", int(best_reward))
                d.metric("Epsilon", f"{epsilon:.3f}")
                e, f = st.columns(2)
                e.metric("20-episode average", f"{moving_average:.2f}")
                f.metric("Replay memory size", len(memory))
            fig = plot_rewards(episode_rewards, moving_average_rewards)
            chart_placeholder.pyplot(fig)
            plt.close(fig)

            if len(episode_rewards) >= 20 and moving_average >= 475:
                threshold_episode = episode + 1
                status_placeholder.success(f"Training threshold reached at episode {threshold_episode}.")
                break
            status_placeholder.info(f"Training in progress on {device}...")
    finally:
        env.close()

    progress_bar.progress(1.0)
    st.success("Training completed.")
    st.subheader("Final training summary")
    st.write(f"Episodes completed: {len(episode_rewards)}")
    st.write(f"Best training reward: {best_reward:.0f}")
    st.write(f"Final epsilon: {epsilon:.3f}")
    st.write(f"Final 20-episode average: {np.mean(episode_rewards[-20:]):.2f}")
    st.write(f"Best-training-episode checkpoint saved locally to {CHECKPOINT}")
    if threshold_episode is None:
        st.info("Training threshold was not reached in this run.")
    st.caption("Training rewards are not an independent evaluation of the policy.")


def main():
    st.set_page_config(page_title="DQN CartPole Dashboard", layout="wide")
    st.title("Deep Q-Network | CartPole")
    st.write("Train an agent to balance a pole and monitor its learning in real time.")
    st.sidebar.header("Training settings")
    number_of_episodes = st.sidebar.slider("Number of episodes", 50, 500, 300, 50)
    learning_rate = st.sidebar.selectbox("Learning rate", [0.01, 0.001, 0.0005, 0.0001], index=1)
    gamma = st.sidebar.slider("Discount factor (gamma)", 0.80, 0.99, 0.99, 0.01)
    epsilon_decay = st.sidebar.slider("Epsilon decay", 0.980, 0.999, 0.995, 0.001, format="%.3f")
    seed = int(st.sidebar.number_input("Random seed", min_value=0, value=42, step=1))
    st.caption("Academic reinforcement learning project • Master of Data Science, NUST")
    if st.button("Start training", type="primary"):
        run_training(number_of_episodes, learning_rate, gamma, epsilon_decay, seed)
    else:
        st.info("Choose your training parameters and select Start training.")


if __name__ == "__main__":
    main()
