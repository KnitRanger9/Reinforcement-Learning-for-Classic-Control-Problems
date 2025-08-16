
---

# Reinforcement Learning Project

**Submitted by:**  
DA24M025 : Teja Yelagandula  
DA24M004 : Aritra Maji

This repository contains implementations of SARSA and Q-Learning algorithms to solve various Gymnasium environments, including:  
- CartPole-v1  
- MountainCar-v0  
- MiniGrid-Dynamic-Obstacles-5x5-v0 (bonus environment for partial observability)

We compare different hyperparameter configurations, track runs using Weights \& Biases (wandb), and generate plots to visualize training progress across multiple seeds.

## Table of Contents
1. Project Structure  
2. Environments  
3. Algorithms  
4. Installation \& Setup  
5. Usage  
   - Training Multiple Hyperparameters  
   - Training with Best Hyperparameters  
   - Logging  
6. Plotting \& Results  
7. Evaluation  
8. References

---

## Project Structure

The repository is organized as follows:

```
reinforcement_learning_project/
├── cartpole-v1/
├── MiniGrid-Dynamic-Obstacles-5x5-v0/
├── MountainCar-v0/
├── src/
│   ├── agents/
│   │   ├── qlearning.py        # Q-Learning agent
│   │   └── sarsa.py            # SARSA agent
│   ├── environments/
│   │   └── env_wrapper.py      # Wrapper for Gymnasium environments (discretization, partial observability)
│   ├── utils/
│   │   ├── logger.py           # Logging with wandb
│   │   ├── plotter.py          # Plotting utility (mean/variance of multiple runs)
│   │   └── evaluate.py         # (Optional) Evaluation script
│   ├── train.py                # Main training script for multiple hyperparameter variants
│   ├── train_best.py           # Training script for a single set of "best" hyperparameters
│   └── Trainn.py               # Train MountainCar-v0 with increased episodes
├── requirements.txt            # Python dependencies
├── environment.yml             # Conda environment file (if applicable)
├── README.md                   # This file
└── ...
```

1. **agents/**: Contains the tabular SARSA and Q-Learning implementations.  
2. **environments/**: Contains \texttt{env\_wrapper.py} for discretizing continuous environments (CartPole, MountainCar) and handling partial observability in MiniGrid.  
3. **utils/**: Contains helper modules for logging (\texttt{logger.py}), plotting (\texttt{plotter.py}), and optional evaluation (\texttt{evaluate.py}).  
4. **train.py**: Runs multiple hyperparameter configurations (variants) across multiple seeds, logs via wandb, and plots aggregated results.  
5. **train\_best.py**: Runs a single set of "best" hyperparameters (based on your hyperparameter search).  
6. **requirements.txt / environment.yml**: Lists all dependencies (Gymnasium, wandb, etc.).

---

## Environments

- **CartPole-v1**: Balance a pole on a moving cart.
- **MountainCar-v0**: Push a car up a hill by leveraging momentum.
- **MiniGrid-Dynamic-Obstacles-5x5-v0**: Bonus environment with partial observability and moving obstacles.

All environments are provided via Gymnasium.

---

## Algorithms

1. **SARSA**:
   - Uses epsilon-greedy exploration.
   - On-policy method; updates Q-values using the action actually taken.

2. **Q-Learning**:
   - Uses softmax (Boltzmann) exploration with a temperature parameter.
   - Off-policy method; updates Q-values using the maximum over next-state actions.

Both algorithms maintain a Q-table, with the state space discretized for continuous tasks (CartPole, MountainCar).

---

## Installation \& Setup

1. **Clone the Repository**  
   ```bash
   git clone https://github.com/DA6400-RL-JanMay2025/programming-assignment-01-da24m025_da24m004.git
   cd reinforcement_learning_project
   ```

2. **Install dependencies with pip:** (recommended)
   ```bash
   pip install -r requirements.txt
   ```
   

3. **Weights \& Biases Login**
   ```bash
   wandb login
   ```
   This logs you into your wandb account for tracking experiments.

---

## Usage

### Training Multiple Hyperparameters

Use \texttt{train.py} to run multiple hyperparameter variants for SARSA or Q-Learning. For example:

```bash
# SARSA on CartPole-v1 with default variants
python -m src.train --env CartPole-v1 --algorithm SARSA

# Q-Learning on MountainCar-v0 with increased episodes
python -m src.train --env MountainCar-v0 --algorithm Q-Learning --num_episodes 5000
```

This script:
- Runs each variant (3 by default).
- Averages results across 5 seeds.
- Saves plots to \texttt{experiments/<env>/<algorithm>\_comparison.png}.

### Training with Best Hyperparameters

After identifying the best hyperparameters from wandb logs or your plots, use \texttt{train\_best.py} for a single configuration. For example:

```bash
# Example: Q-Learning on MountainCar-v0 with best hyperparameters
python -m src.train_best --env MountainCar-v0 --algorithm Q-Learning --alpha 0.05 --temperature 2.0 --num_episodes 5000 --num_seeds 5
```

*(On Windows PowerShell, either run on one line or use backticks (\`) for line continuation.)*

### Logging

Each run logs metrics (e.g., \texttt{episode\_return}, \texttt{epsilon/temperature}) to wandb. To disable wandb logging, modify \texttt{logger.py} accordingly.

---

## Plotting \& Results

1. **Default Plotting**  
   After training, the \texttt{plot\_results} function is called to generate a plot showing the mean and variance (or standard deviation) of episodic returns across seeds.  
   The plot is saved to:
   ```
   experiments/<env>/<algorithm>_comparison.png
   ```

2. **Custom Plotting**  
   For custom plots, modify the \texttt{plotter.py} module or create your own plotting scripts.

---

## Evaluation

(Optional) Use \texttt{evaluate.py} to load a trained agent (e.g., a saved Q-table) and compute the average return over multiple episodes. For example:

```bash
python -m src.evaluate --env CartPole-v1 --agent_path saved_models/cartpole_qtable.npy --num_episodes 100
```

*(This requires that you add save/load functionality to your agent classes.)*

---

## References

- Gymnasium Documentation: https://gymnasium.farama.org/  
- MiniGrid Environments: https://github.com/Farama-Foundation/MiniGrid  
- Weights \& Biases Quickstart: https://docs.wandb.ai/quickstart  
- Sutton \& Barto, "Reinforcement Learning: An Introduction" (2nd Edition): http://incompleteideas.net/book/the-book-2nd.html

--- 

