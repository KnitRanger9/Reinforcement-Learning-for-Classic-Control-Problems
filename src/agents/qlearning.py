import numpy as np

class QLearningAgent:
    def __init__(self, state_space, action_space, alpha=0.1, gamma=0.99, temperature=1.0):
        self.state_space = state_space
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.temperature = temperature
        self.q_table = np.zeros((state_space, action_space))

    def choose_action(self, state):
        q_values = self.q_table[state]
        exp_q = np.exp(q_values / self.temperature)
        probs = exp_q / np.sum(exp_q)
        return np.random.choice(self.action_space, p=probs)  # Softmax exploration

    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state, action]
        next_q = np.max(self.q_table[next_state]) if not done else 0
        target = reward + self.gamma * next_q
        self.q_table[state, action] += self.alpha * (target - current_q)

    def decay_temperature(self, decay_rate=0.995, min_temperature=0.1):
        self.temperature = max(min_temperature, self.temperature * decay_rate)