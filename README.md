# Deep Reinforcement Learning · CartPole

**Haikali Haikali | Master of Data Science, Namibia University of Science and Technology (NUST)**

A Deep Q-Network (DQN) agent that learns to balance a pole in Gymnasium's CartPole-v1 environment. A Streamlit dashboard exposes the learning process rather than treating training as a black box.

## Project at a glance

| Component | Approach |
| --- | --- |
| Environment | CartPole-v1 (four observations, two discrete actions) |
| Neural network | 4 → 128 → 128 → 2, ReLU hidden layers |
| Learning algorithm | DQN with experience replay and a separate target network |
| Optimisation | Adam and mean squared Bellman error |
| Exploration | Epsilon-greedy policy with decay |
| Visualisation | Streamlit live metrics, episode rewards and rolling averages |

## How it works

1. The agent observes the current cart and pole state and selects an action.
2. The resulting transition is stored in the replay buffer.
3. Random mini-batches are used to update the policy network against bootstrap targets from the target network.
4. Epsilon decays and the target network is periodically synchronised.
5. The dashboard tracks progress and saves model weights from the best training episode.

The original coursework used a replay buffer of 10,000 transitions, batch size 64, target network synchronisation every 10 episodes and a 20-episode moving-average training threshold of 475.

## Run locally

Use Python 3.11 or 3.12 in a fresh virtual environment, or a compatible Conda environment.

```bash
git clone https://github.com/HHaikali/deep-reinforcement-learning-cartpole.git
cd deep-reinforcement-learning-cartpole
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose the number of episodes, learning rate, discount factor and epsilon decay in the sidebar, then select **Start training**. Adjust the seed to explore variability between runs. Training creates a local model checkpoint; no weights are bundled with the repository.

## What I learnt

- Implementing the DQN training loop and the Bellman update with PyTorch.
- Understanding the role of experience replay, target networks and exploration.
- Monitoring learning stability through reward curves and moving averages.
- Building an interactive interface for communicating model behaviour.

## Evaluation and limitations

Training reward is not independent evidence of generalisation. The dashboard's 475-point rolling-average threshold is a project-specific stopping rule, **not** a formal benchmark result. Performance varies with the random seed and hyperparameters. A future extension would evaluate the greedy policy over fresh episodes and report mean, variance and results across multiple seeds.

## About this portfolio edition

Adapted and transcribed from my original 2026 NUST reinforcement learning coursework and its source-code documentation. The original standalone Python file was unavailable during portfolio preparation. This edition retains the documented architecture, replay memory, main training workflow and dashboard, with small maintenance changes (seed control, time-limit bootstrapping, target update indexing, figure cleanup and clearer performance labels). Syntax was checked during preparation; end-to-end training has not yet been re-run in this edition.

## Next steps

- Compare DQN hyperparameters and evaluate across multiple seeds.
- Add a separate greedy-policy evaluation script and report held-out results.
- Compare against a simple random-action baseline.

**Tools:** Python · PyTorch · Gymnasium · NumPy · Matplotlib · Streamlit

**Author:** Haikali Haikali · [GitHub profile](https://github.com/HHaikali)
