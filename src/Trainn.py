import numpy as np
import argparse
from src.agents.sarsa import SARSAAgent
from src.agents.qlearning import QLearningAgent
from src.environments.env_wrapper import EnvWrapper
from src.utils.logger import Logger
from src.utils.plotter import plot_results

def train(agent, env, num_episodes, seed, logger, variant):
    """
    Train loop for both SARSA (with epsilon-greedy) and Q-Learning (with softmax).
    Includes changes to handle MountainCar more effectively.
    """
    import numpy as np
    np.random.seed(seed)

    # Seed the underlying gym spaces
    if hasattr(env.env.action_space, "seed"):
        env.env.action_space.seed(seed)
    if hasattr(env.env, "observation_space") and hasattr(env.env.observation_space, "seed"):
        env.env.observation_space.seed(seed)

    returns = []

    for episode in range(num_episodes):
        # Reset environment (discretized state from EnvWrapper)
        reset_output = env.reset()
        state = reset_output[0] if isinstance(reset_output, tuple) else reset_output
        if isinstance(state, tuple):
            state = state[0]

        action = agent.choose_action(state)
        episode_return = 0
        terminated, truncated = False, False

        while not (terminated or truncated):
            next_output = env.step(action)
            # For MiniGrid, next_output might have 4 elements
            if len(next_output) == 4:
                next_state, reward, done_flag, _ = next_output
                terminated, truncated = done_flag, False
            else:
                next_state, reward, done_flag = next_output
                terminated, truncated = done_flag, False

            if isinstance(next_state, tuple):
                next_state = next_state[0]

            # Distinguish SARSA vs. Q-Learning
            if hasattr(agent, 'epsilon'):  # SARSA
                next_action = agent.choose_action(next_state)
                agent.update(state, action, reward, next_state, next_action, (terminated or truncated))
                action = next_action
            else:  # Q-Learning
                agent.update(state, action, reward, next_state, (terminated or truncated))
                action = agent.choose_action(next_state)

            state = next_state
            episode_return += reward

        # Decay exploration parameter
        if hasattr(agent, 'epsilon'):
            agent.decay_epsilon()
        else:
            agent.decay_temperature()

        returns.append(episode_return)
        logger.log({
            "episode_return": episode_return,
            "epsilon/temperature": agent.epsilon if hasattr(agent, 'epsilon') else agent.temperature
        }, episode)

    return returns

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="MountainCar-v0",
                        choices=["CartPole-v1", "MountainCar-v0", "MiniGrid-Dynamic-Obstacles-5x5-v0"])
    parser.add_argument("--algorithm", type=str, default="SARSA", choices=["SARSA", "Q-Learning"])
    # Increased default episodes for better MountainCar performance
    parser.add_argument("--num_episodes", type=int, default=5000)
    parser.add_argument("--num_seeds", type=int, default=5)
    args = parser.parse_args()

    env = EnvWrapper(args.env)
    results = {}

    # Example hyperparameters that are more suitable for MountainCar
    if args.algorithm == "SARSA":
        # Start with higher epsilon to encourage more exploration
        hyperparams = [
            {"alpha": 0.1, "epsilon": 1.0},
            {"alpha": 0.1, "epsilon": 0.5},
            {"alpha": 0.2, "epsilon": 1.0}
        ]
    else:
        # Softmax exploration: start with higher temperature to explore widely
        hyperparams = [
            {"alpha": 0.1, "temperature": 2.0},
            {"alpha": 0.05, "temperature": 5.0},
            {"alpha": 0.2, "temperature": 3.0}
        ]

    for idx, config in enumerate(hyperparams):
        variant = f"Variant {idx+1}"
        all_returns = []
        for seed in range(args.num_seeds):
            logger = Logger(
                project_name=f"rl_project_{args.env}",
                run_name=f"{args.algorithm}_{variant}_seed{seed}",
                config=config
            )

            if args.algorithm == "SARSA":
                agent = SARSAAgent(
                    state_space=env.discrete_state_space,
                    action_space=env.action_space,
                    alpha=config["alpha"],
                    epsilon=config["epsilon"]
                )
            else:
                agent = QLearningAgent(
                    state_space=env.discrete_state_space,
                    action_space=env.action_space,
                    alpha=config["alpha"],
                    temperature=config["temperature"]
                )

            returns = train(agent, env, args.num_episodes, seed, logger, variant)
            all_returns.append(returns)
            logger.finish()

        results[variant] = {"returns": np.array(all_returns)}

    # Plot results
    plot_results(
        results, args.env, args.algorithm,
        f"experiments/{args.env.lower()}/{args.algorithm}_comparison.png"
    )

if __name__ == "__main__":
    main()
