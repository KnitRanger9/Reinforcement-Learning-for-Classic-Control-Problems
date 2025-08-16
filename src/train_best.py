import numpy as np
import argparse
from src.agents.sarsa import SARSAAgent
from src.agents.qlearning import QLearningAgent
from src.environments.env_wrapper import EnvWrapper
from src.utils.logger import Logger
from src.utils.plotter import plot_results

def train(agent, env, num_episodes, seed, logger):
    np.random.seed(seed)

    # Seed the environment's action and observation spaces if available
    if hasattr(env.env.action_space, "seed"):
        env.env.action_space.seed(seed)
    if hasattr(env.env, "observation_space") and hasattr(env.env.observation_space, "seed"):
        env.env.observation_space.seed(seed)

    returns = []

    for episode in range(num_episodes):
        # Reset environment (for MiniGrid, returns (discretized_state, raw_state))
        reset_output = env.reset()
        state = reset_output[0] if isinstance(reset_output, tuple) else reset_output
        if isinstance(state, tuple):
            state = state[0]

        action = agent.choose_action(state)
        episode_return = 0
        terminated, truncated = False, False

        while not (terminated or truncated):
            next_output = env.step(action)
            if len(next_output) == 4:
                next_state, reward, done_flag, _ = next_output
                terminated, truncated = done_flag, False
            else:
                next_state, reward, done_flag = next_output
                terminated, truncated = done_flag, False

            if isinstance(next_state, tuple):
                next_state = next_state[0]

            # SARSA vs. Q-Learning update
            if hasattr(agent, 'epsilon'):  # SARSA
                next_action = agent.choose_action(next_state)
                agent.update(state, action, reward, next_state, next_action, (terminated or truncated))
                action = next_action
            else:  # Q-Learning
                agent.update(state, action, reward, next_state, (terminated or truncated))
                action = agent.choose_action(next_state)

            state = next_state
            episode_return += reward

        # Decay exploration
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
    parser.add_argument("--env", type=str, default="CartPole-v1",
                        choices=["CartPole-v1", "MountainCar-v0", "MiniGrid-Dynamic-Obstacles-5x5-v0"],
                        help="Which environment to run.")
    parser.add_argument("--algorithm", type=str, default="SARSA", choices=["SARSA", "Q-Learning"],
                        help="Which algorithm to use.")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Learning rate.")
    parser.add_argument("--epsilon", type=float, default=0.1,
                        help="Epsilon for SARSA (ignored by Q-Learning).")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Temperature for Q-Learning (ignored by SARSA).")
    parser.add_argument("--num_episodes", type=int, default=500,
                        help="Number of episodes for training.")
    parser.add_argument("--num_seeds", type=int, default=5,
                        help="Number of random seeds to average over.")
    args = parser.parse_args()

    # Create environment
    env = EnvWrapper(args.env)

    # Prepare arrays for storing runs across seeds
    all_returns = []

    # We'll log and plot under a single 'BestParams' variant
    variant = "BestParams"

    for seed in range(args.num_seeds):
        # Initialize logger (WandB or any other logger)
        logger = Logger(
            project_name=f"rl_project_{args.env}",
            run_name=f"{args.algorithm}_{variant}_seed{seed}",
            config={
                "alpha": args.alpha,
                "epsilon": args.epsilon,
                "temperature": args.temperature
            }
        )

        # Create agent with best hyperparams
        if args.algorithm == "SARSA":
            agent = SARSAAgent(
                state_space=env.discrete_state_space,
                action_space=env.action_space,
                alpha=args.alpha,
                epsilon=args.epsilon
            )
        else:  # Q-Learning
            agent = QLearningAgent(
                state_space=env.discrete_state_space,
                action_space=env.action_space,
                alpha=args.alpha,
                temperature=args.temperature
            )

        # Train
        returns = train(agent, env, args.num_episodes, seed, logger)
        all_returns.append(returns)

        logger.finish()

    # Build results dictionary to plot
    results = {
        variant: {"returns": np.array(all_returns)}
    }

    # Plot the mean/variance across seeds
    from src.utils.plotter import plot_results
    plot_results(
        results,
        args.env,
        args.algorithm,
        f"experiments/{args.env.lower()}/{args.algorithm}_best_params.png"
    )

if __name__ == "__main__":
    main()
