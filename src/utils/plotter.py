import matplotlib.pyplot as plt
import numpy as np

def plot_results(results, env_name, algorithm, save_path):
    plt.figure(figsize=(10, 6))
    for variant, data in results.items():
        mean_returns = np.mean(data['returns'], axis=0)
        std_returns = np.std(data['returns'], axis=0)
        episodes = np.arange(len(mean_returns))
        plt.plot(episodes, mean_returns, label=f"{algorithm} {variant}")
        plt.fill_between(episodes, mean_returns - std_returns, mean_returns + std_returns, alpha=0.2)
    plt.xlabel("Episode Number")
    plt.ylabel("Episodic Return")
    plt.title(f"{algorithm} ({env_name})")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()